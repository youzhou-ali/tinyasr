//! Local, single-model transcription endpoint for HachimoDock.
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Multipart, State},
    http::{HeaderMap, StatusCode, header::AUTHORIZATION},
    routing::post,
};
use hound::{SampleFormat, WavReader};
use serde_json::{Value, json};
use std::{fs, io::Cursor, sync::Arc};
use subtle::ConstantTimeEq;
use tinyasr::{Models, Transcription};
use tokio::{net::TcpListener, sync::Semaphore, task};

const MODEL: &str = "tinyasr-zh";
const LIMIT: usize = 4 * 1024 * 1024;
const MAX_SAMPLES: u32 = 120 * tinyasr::SAMPLE_RATE;

struct Service {
    models: Models,
    authorization: String,
    slot: Arc<Semaphore>,
}

fn audio(bytes: &[u8]) -> Result<Vec<f32>, StatusCode> {
    let invalid = StatusCode::UNPROCESSABLE_ENTITY;
    let mut wav = WavReader::new(Cursor::new(bytes)).map_err(|_| invalid)?;
    let spec = wav.spec();
    if spec.channels != 1
        || spec.sample_rate != tinyasr::SAMPLE_RATE
        || spec.sample_format != SampleFormat::Int
        || spec.bits_per_sample != 16
        || wav.len() == 0
        || wav.len() > MAX_SAMPLES
    {
        return Err(invalid);
    }
    wav.samples::<i16>()
        .map(|s| s.map(|v| v as f32 / 32768.0).map_err(|_| invalid))
        .collect()
}

fn recognize(models: &Models, samples: &[f32]) -> String {
    let mut file = Transcription::new(models, "zh-Hans", 3).expect("validated model");
    file.set_context(&[("哈基米 GitHub Codex API Git Issue bug", 2.0)], 1.5);
    file.push(samples);
    file.finish();
    let mut text = String::new();
    for word in file.flatten() {
        if !text.is_empty() && !word.join {
            text.push(' ');
        }
        text.push_str(&word.text);
    }
    text
}

async fn transcribe(
    State(service): State<Arc<Service>>,
    headers: HeaderMap,
    mut form: Multipart,
) -> Result<Json<Value>, StatusCode> {
    let auth = headers.get(AUTHORIZATION).ok_or(StatusCode::UNAUTHORIZED)?;
    if !bool::from(auth.as_bytes().ct_eq(service.authorization.as_bytes())) {
        return Err(StatusCode::UNAUTHORIZED);
    }

    let mut samples = None;
    let mut model = None;
    while let Some(field) = form.next_field().await.map_err(|e| e.status())? {
        match field.name() {
            Some("model") if model.is_none() => {
                model = Some(field.text().await.map_err(|e| e.status())?);
            }
            Some("file") if samples.is_none() => {
                samples = Some(audio(&field.bytes().await.map_err(|e| e.status())?)?);
            }
            Some("file" | "model") => return Err(StatusCode::BAD_REQUEST),
            _ => (),
        }
    }
    if model.as_deref() != Some(MODEL) {
        return Err(StatusCode::BAD_REQUEST);
    }
    let samples = samples.ok_or(StatusCode::BAD_REQUEST)?;
    // Keep the permit in the blocking task even if the HTTP client disconnects.
    let permit = service
        .slot
        .clone()
        .try_acquire_owned()
        .map_err(|_| StatusCode::TOO_MANY_REQUESTS)?;
    let text = task::spawn_blocking(move || {
        let _permit = permit;
        recognize(&service.models, &samples)
    })
    .await
    .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    Ok(Json(json!({"text":text})))
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let key = fs::read_to_string("/run/secrets/asr_key").expect("missing ASR key");
    let key = key.trim();
    assert!(
        key.len() >= 32 && key.bytes().all(|c| c.is_ascii_graphic()),
        "invalid ASR key"
    );
    // Queue connections during cold model loading after a container restart.
    let listener = TcpListener::bind("0.0.0.0:8080").await.expect("bind");
    let mut models =
        Models::load_file("/models/zh.tzf", "/models/silero_vad.onnx").expect("model load");
    models.set_threads(2);
    Transcription::new(&models, "zh-Hans", 3).expect("Simplified Chinese model required");

    let app = Router::new()
        .route("/v1/audio/transcriptions", post(transcribe))
        .layer(DefaultBodyLimit::max(LIMIT))
        .with_state(Arc::new(Service {
            models,
            authorization: format!("Bearer {key}"),
            slot: Arc::new(Semaphore::new(1)),
        }));
    axum::serve(listener, app).await.expect("serve");
}

#[cfg(test)]
mod tests {
    use super::*;
    use hound::{WavSpec, WavWriter};

    fn wave(rate: u32, channels: u16) -> Vec<u8> {
        let mut buf = Cursor::new(Vec::new());
        let mut w = WavWriter::new(
            &mut buf,
            WavSpec {
                channels,
                sample_rate: rate,
                bits_per_sample: 16,
                sample_format: SampleFormat::Int,
            },
        )
        .unwrap();
        w.write_sample(i16::MIN).unwrap();
        w.write_sample(16384i16).unwrap();
        w.finalize().unwrap();
        buf.into_inner()
    }

    #[test]
    fn converts_hachimodock_wav() {
        assert_eq!(audio(&wave(16000, 1)).unwrap(), vec![-1.0, 0.5]);
    }

    #[test]
    fn rejects_unsupported_or_truncated_audio() {
        assert!(audio(&wave(44100, 1)).is_err());
        assert!(audio(&wave(16000, 2)).is_err());
        assert!(audio(&wave(16000, 1)[..46]).is_err());
        assert!(audio(b"not a wave").is_err());
    }
}
