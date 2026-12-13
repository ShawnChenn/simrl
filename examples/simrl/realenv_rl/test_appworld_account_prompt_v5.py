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

import unittest
from copy import deepcopy

from .appworld_prompt_v5 import refine_account_prompt


class AccountPromptTest(unittest.TestCase):
    def test_card_prompt_preserves_shared_contract_and_historical_funds(self):
        contract = {"projected_writes": ["users", "transactions"], "rules": ["common"]}
        original = deepcopy(contract)
        for balance in (0, 100):
            with self.subTest(balance=balance):
                card = {"payment_card_id": 7, "balance_at_task_start": balance, "expired_at_task_start": False}
                payload = {
                    "action": {"name": "venmo__create_transaction", "arguments": {"amount": 50, "payment_card_id": 7}},
                    "initial_state": {"funding_card": card},
                    "tool": contract,
                    "schema": {"users": {}, "transactions": {}},
                }
                refine_account_prompt(payload)
                self.assertEqual(contract, original)
                self.assertEqual(payload["tool"]["projected_writes"], ["transactions"])
                self.assertEqual(list(payload["schema"]), ["transactions"])
                self.assertEqual(payload["initial_state"], {"funding_card": card})
                self.assertEqual(list(payload)[-2:], ["initial_state", "action"])

        for card_id in (None, 6, 7):
            with self.subTest(card_id=card_id):
                payload = {
                    "action": {"name": "venmo__create_transaction", "arguments": {"payment_card_id": card_id}},
                    "initial_state": {"funding_card": {"payment_card_id": 7}} if card_id != 7 else {},
                    "tool": contract,
                    "schema": {"users": {}, "transactions": {}},
                }
                before = deepcopy(payload)
                refine_account_prompt(payload)
                self.assertEqual(payload, before)
                self.assertIs(payload["tool"], contract)

    def test_external_like_specialization_requires_matching_evidence_and_absent_projected_row(self):
        for present, target, narrowed in ((True, 8, False), (False, 9, False), (False, None, False), (False, 8, True)):
            with self.subTest(present=present, target=target):
                writes = ["transactions", "transaction_likes"]
                hist = {"external_transaction": {"transaction_id": target, "visibility_at_task_start": "private"}}
                payload = {
                    "action": {"name": "venmo__like_transaction", "arguments": {"transaction_id": 8}},
                    "tool": {"projected_writes": writes},
                    "schema": dict.fromkeys(writes, {}),
                    "current_lookups": {"rows": {"transactions": {"present": present}}},
                    "initial_state": hist if target is not None else {},
                }
                before = deepcopy(payload)
                refine_account_prompt(payload)
                if narrowed:
                    self.assertEqual(list(payload["schema"]), ["transaction_likes"])
                    self.assertEqual(payload["initial_state"], hist)
                else:
                    self.assertEqual(payload, before)


if __name__ == "__main__":
    unittest.main()
