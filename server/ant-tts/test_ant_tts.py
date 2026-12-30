from contextlib import closing
import http.client
import io
import json
import threading
import unittest
import wave
from unittest.mock import patch

import ant_tts as app


class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.server = app.ThreadingHTTPServer(("127.0.0.1", 0), app.Speech)
        self.token = app.Fernet.generate_key().decode()
        self.server.sealed_key = app.Fernet(self.token.encode()).encrypt(b"mock-upstream")
        worker = threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True)
        worker.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.request = dict(model=app.MODEL, input="我在呢", voice="Cherry", response_format="wav")

    def post(self, token=None):
        with closing(http.client.HTTPConnection(*self.server.server_address, timeout=3)) as c:
            c.request("POST", "/v1/audio/speech", json.dumps(self.request).encode(),
                      {"Authorization": "Bearer " + (token or self.token), "Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, r.read()

    @patch("ant_tts.fetch")
    def test_wav(self, fetch):
        out = io.BytesIO()
        with wave.open(out, "wb") as wav:
            wav.setparams((1, 2, 24000, 0, "NONE", ""))
            wav.writeframes(bytes(4800))
        url = "http://dashscope-result-bj.oss-cn-beijing.aliyuncs.com/result.wav?x=1"
        audio = bytearray(out.getvalue())
        audio[4:8] = b"\xbf\xff\xff\x7f"
        audio[40:44] = b"\x9b\xff\xff\x7f"
        fetch.side_effect = [json.dumps({"output": {"audio": {"url": url}}}), bytes(audio)]
        self.assertEqual(self.post(), (200, out.getvalue()))
        upstream, audio = [c.args[0] for c in fetch.call_args_list]
        self.assertEqual(upstream.full_url, app.ENDPOINT)
        self.assertEqual(upstream.get_header("Authorization"), "Bearer mock-upstream")
        self.assertEqual(json.loads(upstream.data)["input"]["text"], "我在呢")
        self.assertEqual(audio.full_url, url.replace("http:", "https:"))
        self.assertIsNone(audio.get_header("Authorization"))

    @patch("ant_tts.fetch")
    def test_bad_input(self, fetch):
        self.assertEqual(self.post("wrong")[0], 401)
        self.assertEqual(self.post(app.Fernet.generate_key().decode())[0], 401)
        self.request["input"] = ""
        self.assertEqual(self.post()[0], 400)
        self.request.update(input="test", model="other")
        self.assertEqual(self.post()[0], 400)
        fetch.assert_not_called()

    def test_truncated_wav(self):
        out = io.BytesIO()
        with wave.open(out, "wb") as wav:
            wav.setparams((1, 2, 24000, 0, "NONE", ""))
            wav.writeframes(bytes(100))
        with self.assertRaises(ValueError):
            app.normalize_wav(out.getvalue()[:-2])

    @patch("ant_tts.fetch")
    def test_wrong_origin(self, fetch):
        fetch.return_value = '{"output":{"audio":{"url":"https://example.org/audio.wav"}}}'
        self.assertEqual(self.post()[0], 502)
        self.assertEqual(fetch.call_count, 1)
