#!/usr/bin/env python3
"""VT-WAM HTTP inference server for real-robot deployment."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / "src"):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import numpy as np

from deployment.infer_core import VTWAMRobotInference, compose_infer_cfg

logger = logging.getLogger(__name__)


def _make_handler(policy: VTWAMRobotInference):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            logger.info("%s - %s", self.address_string(), fmt % args)

        def do_GET(self):
            if self.path not in ("/health", "/healthz"):
                self.send_error(404)
                return
            body = {
                "status": "ok",
                "inference": "vtwam_robot",
                "action_horizon": policy.action_horizon,
                "num_video_frames": policy.num_video_frames,
                "num_inference_steps": policy.num_inference_steps,
                "has_tactile_expert": policy.has_tactile_expert,
                "supported_inference_modes": ["visual_cache", "joint"],
                "recommended_mode": "visual_cache",
            }
            self._json_response(200, body)

        def do_POST(self):
            if self.path != "/act":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            try:
                data = json.loads(self.rfile.read(length).decode("utf-8"))
            except json.JSONDecodeError as exc:
                self._json_response(400, {"error": f"invalid json: {exc}"})
                return

            try:
                wrist = np.asarray(data["wrist"], dtype=np.uint8)
                state = np.asarray(data["state"], dtype=np.float32)
                instruction = str(data.get("instruction", ""))
                mode = str(data.get("inference_mode", "visual_cache"))
                tac1_def = data.get("tactile1_deform")
                tac2_def = data.get("tactile2_deform")
                result = policy.infer_numpy(
                    wrist,
                    state,
                    instruction,
                    tactile1_deform=None if tac1_def is None else np.asarray(tac1_def, dtype=np.float32),
                    tactile2_deform=None if tac2_def is None else np.asarray(tac2_def, dtype=np.float32),
                    inference_mode=mode,
                )
                self._json_response(
                    200,
                    {
                        "action": result["action"].tolist(),
                        "action_horizon": result["action_horizon"],
                        "inference_mode": result["inference_mode"],
                    },
                )
            except KeyError as exc:
                self._json_response(400, {"error": f"missing field: {exc}"})
            except ValueError as exc:
                self._json_response(400, {"error": f"bad input: {exc}"})
            except Exception as exc:
                logger.exception("act failed")
                self._json_response(500, {"error": str(exc)})

        def _json_response(self, code: int, payload: object) -> None:
            self.send_response(code)
            self.send_header("Content-type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode("utf-8"))

    return Handler


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s [%(filename)s] %(message)s")

    parser = argparse.ArgumentParser(description="VT-WAM robot HTTP inference server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8799)
    args, hydra_argv = parser.parse_known_args()

    old_argv = sys.argv
    try:
        sys.argv = [sys.argv[0]] + hydra_argv
        cfg = compose_infer_cfg(overrides=hydra_argv or None)
    finally:
        sys.argv = old_argv

    policy = VTWAMRobotInference(cfg)
    httpd = HTTPServer((args.host, args.port), _make_handler(policy))
    logger.info("VT-WAM server listening on http://%s:%s (GET /health, POST /act)", args.host, args.port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("shutdown")
        httpd.shutdown()


if __name__ == "__main__":
    main()
