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

"""Opt-in AppWorld prompt refinements using the action and its pre-call inputs."""


def refine_account_prompt(payload):
    """Specialize possible writes by funding source or projection membership, before choosing an outcome."""
    action = payload["action"]
    api, args = action["name"], action["arguments"]
    tool = payload["tool"]
    if "projected_writes" not in tool:
        return

    rows = payload.get("current_lookups", {}).get("rows", {})
    initial = payload.get("initial_state", {})
    if api == "venmo__create_transaction" and args.get("payment_card_id") is not None:
        card_id = args["payment_card_id"]
        card = initial.get("funding_card")
        if card is None or card["payment_card_id"] != card_id:
            return
        writes = ["transactions"]
        rules = (
            "The selected payment_card_id funds this transfer. Match receiver_email to a distinct user. "
            "Read the selected card's opening funds and expiry in initial_state.funding_card. "
            "Adjust the opening funds using only observed later credits and debits on this card. "
            "If none are visible, use the opening funds as the estimate for this call. "
            "The current card balance is unobserved. Never assume an unobserved top-up.",
            "Compare current_lookups.amount_as_float with the available card funds. An expired card or "
            "insufficient card funds returns the applicable API error and changes={}. A zero balance "
            "cannot cover a positive charge. The actor's Venmo balance stays unchanged on every branch.",
            "On success insert one transactions row at next_row_ids.transactions with sender_id=actor_id, "
            "receiver_id from the email lookup, the float amount, description, private and like_count=0. "
            "The success response uses this transaction ID.",
        )
    elif api == "venmo__like_transaction":
        target = initial.get("external_transaction")
        if (
            rows.get("transactions", {}).get("present") is not False
            or target is None
            or target["transaction_id"] != args.get("transaction_id")
        ):
            return
        writes = ["transaction_likes"]
        rules = (
            "This transaction is outside the actor's transactions projection. Its native visibility "
            "at task start is in initial_state.external_transaction. Use more recent facts if supplied. "
            "A public target permits a like while it exists. Check current_lookups.rows.transaction_likes.present "
            "for the actor's existing membership.",
            "On a successful first like insert only the addressed transaction_likes key with value {}. "
            "The transaction's counter belongs outside the projection. A missing native target, an "
            "unauthorized private target, or an existing membership gives an error and changes={}.",
        )
    elif api == "venmo__approve_payment_request" and args.get("payment_card_id") is None:
        writes = ["users", "transactions", "payment_requests"]
        rules = (
            "Read the pending request and the actor's balance from current_lookups.rows. "
            "Approval requires actor_id to be the receiver, a different sender, both decision timestamps "
            "null, and venmo_balance >= request amount. On failure return the API error and changes={}.",
            'On success emit exactly three tables. Begin changes with "users" and debit venmo_balance '
            "by the request amount. "
            'Next insert into "transactions" at next_row_ids.transactions from the actor to the request sender, '
            'copying amount, description and private with like_count=0. Finally update "payment_requests". Copy '
            "the addressed row and set approved_at=task_time_sqlite. Close changes immediately after this row.",
        )
    elif api == "spotify__delete_account":
        writes = tool["projected_writes"]
        rules = (
            "On success visit the tables in projected_writes in order. For each table take every current "
            "key in current_lookups.actor_row_keys_by_table. Set the value of each entire row to the JSON "
            'literal null, for example {"music_players":{"<existing key>":null}}. This same row deletion '
            "encoding applies to tables with fields and to membership tables. An object holding null "
            "fields would leave the row present. Copy composite keys intact. The three likes tables persist.",
        )
    else:
        return

    # Each payload owns its narrowed view. The full decoder still permits any actor table.
    payload["tool"] = {**tool, "projected_writes": writes, "rules": rules}
    payload["schema"] = {table: payload["schema"][table] for table in writes}
    if api in {"venmo__like_transaction", "venmo__create_transaction"}:
        # Keep the selected historical evidence next to the call with its time scope intact.
        payload["initial_state"] = payload.pop("initial_state")
        payload["action"] = payload.pop("action")
