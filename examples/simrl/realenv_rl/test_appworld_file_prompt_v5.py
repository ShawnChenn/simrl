# Copyright 2026 Individual Contributor
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import unittest
from copy import deepcopy

from .appworld_prompt import ADDRESSED_WRITE_TABLES, API_RULES
from .eval_state import ARCHIVE_PATH_PROMPT, ARCHIVE_RESPONSE_GUIDANCE, make_messages


def render(api, args, state, *, home="/home/sam/", version="appworld-contract-v5", **extra):
    contract = {"name": api, "rules": API_RULES[api]}
    if api in ADDRESSED_WRITE_TABLES:
        contract["projected_writes"] = ADDRESSED_WRITE_TABLES[api]
    row = {
        "app": "file_system",
        "actor_id": 7,
        "next_ids": {},
        "state_before": state,
        "action_context": {"home_directory_path": home},
        "action": {"name": api, "arguments": args},
        **extra,
    }
    originals = deepcopy((row, contract))
    messages = make_messages(
        {"task_time": "2026-01-01T00:00:00"},
        row,
        state,
        paired=True,
        contract=contract,
        contract_variant=version,
    )
    assert (row, contract) == originals
    return messages[1]["content"]


class FilePromptTest(unittest.TestCase):
    def test_archive_response_rule_preserves_projected_keys_and_only_applies_to_joint_compression(self):
        state = {"directories": {"~/": {}, "~/docs/": {}}, "files": {"~/docs/a.txt": {"content": "a"}}}
        for api, args, absolute_path in (
            ("file_system__compress_directory", {"directory_path": "~/docs"}, "/home/sam/docs.zip"),
            (
                "file_system__compress_directory",
                {"directory_path": "~/docs", "compressed_file_path": "~/b.tar"},
                "/home/sam/b.tar",
            ),
            ("file_system__show_file", {"file_path": "~/docs/a.txt"}, None),
        ):
            row = {
                "app": "file_system",
                "actor_id": 7,
                "next_ids": {},
                "state_before": state,
                "action_context": {"home_directory_path": "/home/sam/"},
                "action": {"name": api, "arguments": args},
            }
            for paired in (True, False):
                with self.subTest(api=api, args=args, paired=paired):
                    options = {"paired": paired, "contract": {"name": api, "rules": API_RULES[api]}}
                    episode = {"task_time": "2026-01-01"}
                    v5 = make_messages(episode, row, state, contract_variant="appworld-contract-v5", **options)
                    candidate = make_messages(episode, row, state, contract_variant=ARCHIVE_PATH_PROMPT, **options)
                    if paired and absolute_path:
                        self.assertEqual(candidate[1], v5[1])
                        self.assertEqual(candidate[0]["content"], v5[0]["content"] + ARCHIVE_RESPONSE_GUIDANCE)
                        target = json.loads(candidate[1]["content"])["current_lookups"]["file_paths"][
                            "compressed_file_path"
                        ]
                        self.assertEqual(target["absolute_path"], absolute_path)
                        self.assertEqual(target["files_key"], absolute_path.replace("/home/sam/", "~/"))
                    else:
                        self.assertEqual(candidate, v5)

    def test_archive_scope_uses_only_precall_membership(self):
        api = "file_system__compress_directory"
        args = {"directory_path": "/home/sam/a/", "compressed_file_path": "~/dest/new/archive.tar"}
        dirs = {"~/": {}, "~/a/": {}, "~/a/sub/": {}}
        files = {
            key: {"content": "original bytes"}
            for key in (
                "~/a/n.txt",
                "~/a/sub/k.txt",
                "~/another/n.txt",
                "~/z.txt",
                "~/dest/new/archive.tar",
            )
        }
        state = {"directories": dirs, "files": files}
        for delete in (False, True):
            with self.subTest(delete=delete):
                params = {**args, "delete_directory": delete, "overwrite": True}
                text = render(api, params, state)
                self.assertEqual(render(api, params, state, gold_changes={"secret": 1}, native_status=999), text)
                payload = json.loads(text)
                self.assertNotIn("state_before", payload)
                self.assertNotIn("original bytes", text)
                self.assertNotIn("~/another/n.txt", text)
                paths = payload["current_lookups"]["file_paths"]
                self.assertEqual(
                    paths["directory_path"],
                    {
                        "directories_key": "~/a/",
                        "present": True,
                        "file_keys_in_source": ["~/a/n.txt", "~/a/sub/k.txt"],
                    },
                )
                self.assertEqual(
                    paths["compressed_file_path"],
                    {
                        "files_key": "~/dest/new/archive.tar",
                        "absolute_path": "/home/sam/dest/new/archive.tar",
                        "present": True,
                        "ancestor_directory_presence": {"~/dest/new/": False, "~/dest/": False, "~/": True},
                    },
                )

    def test_empty_source_with_existing_default_archive_exposes_overwrite_order(self):
        api = "file_system__compress_directory"
        state = {"directories": {"~/": {}}, "files": {"~/a.zip": {"content": "old archive"}}}
        payload = json.loads(render(api, {"directory_path": "~/a", "overwrite": True}, state))
        paths = payload["current_lookups"]["file_paths"]
        self.assertEqual(paths["directory_path"]["file_keys_in_source"], [])
        self.assertFalse(paths["directory_path"]["present"])
        self.assertTrue(paths["compressed_file_path"]["present"])
        self.assertEqual(paths["compressed_file_path"]["absolute_path"], "/home/sam/a.zip")
        self.assertIn("that deletion persists", payload["tool"]["rules"][-1])

    def test_archive_keeps_full_projection_for_other_path_forms(self):
        api = "file_system__compress_directory"
        state = {"directories": {"~/": {}}, "files": {"~/a/img.png": {"content": "bytes"}}}
        for source, archive, home in (
            ("~/a", "~/a/archive.zip", "/home/sam/"),
            ("~/a//b", "~/b.tar", "/home/sam/"),
            ("~/a", "/tmp/a.zip", "/home/sam/"),
            ("~/a", "~/a.gz", "/home/sam/"),
            ("~/a", "~/a.zip", None),
            ("~/a", "~/bad.dir/a.zip", "/home/sam/"),
        ):
            with self.subTest(source=source, archive=archive, home=home):
                args = {"directory_path": source, "compressed_file_path": archive}
                self.assertEqual(
                    render(api, args, state, home=home),
                    render(api, args, state, home=home, version="appworld-contract"),
                )

    def test_binary_move_references_current_content_without_repeating_literal(self):
        api = "file_system__move_file"
        args = {"source_file_path": "~/a.pdf", "destination_file_path": "~/b.pdf"}
        opaque = "binary:97c0d075c1..."
        state = {"directories": {"~/": {}}, "files": {"~/a.pdf": {"content": opaque}}}
        text = render(api, args, state)
        self.assertEqual(text.count(opaque), 1)
        self.assertIn("source_file_path.row.content verbatim", text)
        for files in ({}, {"~/a.pdf": {"content": "hello"}}):
            state = {"directories": {"~/": {}}, "files": files}
            self.assertEqual(render(api, args, state), render(api, args, state, version="appworld-contract"))


if __name__ == "__main__":
    unittest.main()
