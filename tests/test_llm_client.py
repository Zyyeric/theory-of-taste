from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from theory_of_taste.llm_client import LLMSettings, StaticFixtureLLMClient, resolve_llm_client

from tests.test_support import successful_agent_fixture, write_static_llm_fixture


class LLMClientTests(unittest.TestCase):
    def test_resolves_static_client_from_env_folder(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            env_dir = root / "env"
            env_dir.mkdir()
            fixture_path = Path(write_static_llm_fixture(temp_dir, successful_agent_fixture()))
            (env_dir / ".env").write_text(
                "\n".join(
                    [
                        "THEORY_OF_TASTE_LLM_PROVIDER=static",
                        f"THEORY_OF_TASTE_STATIC_LLM_FIXTURE={fixture_path.name}",
                    ]
                )
            )

            settings = LLMSettings.load(project_root=root)
            self.assertEqual("static", settings.provider)
            self.assertEqual(env_dir / ".env", settings.env_path)
            self.assertEqual(root / fixture_path.name, settings.static_fixture_path)

            client = resolve_llm_client(project_root=root)
            self.assertIsInstance(client, StaticFixtureLLMClient)
