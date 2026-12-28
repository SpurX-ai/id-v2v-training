"""Runtime Hugging Face credentials; never persist tokens or put them in child argv."""

from __future__ import annotations

import getpass
import os
import sys
import warnings


def add_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--hf-token",
        metavar="TOKEN",
        help="HF 토큰 직접 전달; 명령 기록/프로세스 목록 노출 주의",
    )
    group.add_argument(
        "--hf-token-env",
        metavar="NAME",
        help="HF 토큰이 있는 환경변수 이름 (값은 명령에 넣지 않음)",
    )
    group.add_argument(
        "--hf-token-prompt",
        action="store_true",
        help="다운로드 시작 시 터미널에서 HF 토큰 숨김 입력",
    )


def resolve_token(args):
    if args is None:
        return None
    token = args.hf_token
    if args.hf_token_env is not None:
        token = os.environ.get(args.hf_token_env)
        if token is None:
            raise ValueError("--hf-token-env로 지정한 환경변수가 설정되지 않았습니다")
    elif args.hf_token_prompt:
        # getpass can fall back to echoed stdin without a terminal; refuse that path.
        if not sys.stdin.isatty():
            raise ValueError(
                "--hf-token-prompt는 터미널이 필요합니다. 작업 실행기는 --hf-token-env를 사용하세요"
            )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                token = getpass.getpass("Hugging Face 토큰 (숨김 입력): ")
        except getpass.GetPassWarning:
            raise ValueError(
                "터미널 숨김 입력을 사용할 수 없습니다. --hf-token-env를 사용하세요"
            ) from None
    if token is not None:
        token = token.strip()
        if not token:
            raise ValueError("Hugging Face 토큰이 비어 있습니다")
    return token


def download_environment(args):
    token = resolve_token(args)
    if token is None:
        return None  # Keep the existing HF_TOKEN/login cache behavior.
    env = os.environ.copy()
    env["HF_TOKEN"] = token
    return env
