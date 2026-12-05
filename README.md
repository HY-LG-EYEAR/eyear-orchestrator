# LG EYEAR Orchestrator

Role-based agents and central decision-making for [EYEAR](https://github.com/HY-LG-EYEAR).

**Maintainer: Jungbin Song**

The Orchestrator reads the home-wide state sent by the World Model (WorldSnapshot 2.0). Cleaning, Noise, Temperature, and Lighting agents make proposals, and the central decision layer turns them into appliance commands and Node speech (questions and replies).

> **Status:** deployed on AWS EC2 as a systemd service and used in the end-to-end demo: Node → MQTT broker → World Model → Orchestrator → appliance simulator, with questions spoken back through the Node.

## Flow

```text
World Model ──WorldSnapshot 2.0 (HTTP)──▶ 4 agents ──proposals──▶ central decision ──validation──▶ device commands
                                                                        │
Node ◀──text to speak (MQTT speak)── central ◀──replies and direct commands (MQTT voice/*)── Node
Device adapter ──execution result──▶ World Model ──(HTTP)──▶ central
```

**How the central layer decides**
1. All four agents read the same snapshot and make proposals. Agents never send commands themselves.
2. **Proposals that do not conflict are accepted as they are.**
3. A conflict is either (a) the vacuum's route: the Cleaning agent proposes keeping the plan that is already running, and the Noise agent proposes `return_to_dock` because the vacuum's next room is not confirmed empty; or (b) a different value proposed for the same device and action. **The options are exactly the agents' proposals, and the LLM chooses one of them.** The LLM cannot create new commands, and the central layer does not add options of its own.
4. If the LLM is unavailable or fails, a deterministic fallback chooses: return to the dock for the route conflict, no change for a value conflict. A choice is reused for up to 15 minutes only while the same conflict continues and the related preferences, people, restrictions, routines, and deadline band are unchanged.
5. Every command is validated before it is sent: supported action and mode, temperature range and step, fresh device state, online state, manual override, user restrictions, and duplicates of commands still in progress.

Notes
- **Pause** stops automatic control only. A command the resident speaks directly ("하이 엘지, 불 켜줘") is still carried out. **Resume** decides again immediately if the last snapshot was received within 120 seconds; otherwise it waits for the next snapshot.
- The LLM is called outside the Orchestrator's lock. If a newer snapshot, a direct command, a pause/resume, or a voice reply arrives while waiting, the decision is recomputed on the newest state. If the Orchestrator was reset or the session changed, the pending decision is discarded.
- Snapshots older than the current `world_revision` of the same session are ignored. Freshness is judged by when a snapshot was received (live and replay alike), so recorded scenarios with past dates still work; the server checks the age of live `as_of` on receipt.
- A command stays pending until a final result (`completed`, `failed`, or `rejected`) arrives for the same session and device. `accepted` and in-progress work never expire by time. If not even `accepted` arrives within 30 seconds, value-setting commands (`set_*`) may be sent again after the next state check, while other commands (such as `start_cleaning`) are marked unknown and are not resent automatically. A cleaning completion is recorded on the routine occurrence the command was issued for.
- Failures with a known transient reason (`busy`, `timeout`, `temporarily_unavailable`) are retried after 5 minutes, at most twice, even if nothing else in the home changes. The retry is evaluated when the next valid snapshot arrives after the 5 minutes (the World Model sends one at least every 30 seconds); there is no separate timer. Rejections and other failures are not repeated automatically.
- Delivery is recorded in three stages: **published** (the transport accepted the message; listed in `commands`), **accepted** by the device (result event), and **completed** (result event). If the transport refuses a publish immediately, the command is listed in `rejected` with `PUBLISH_FAILED`, and a refused question appears in `undelivered` and is not treated as waiting for a reply. Refused commands and questions are tried again with the first snapshot at least 10 seconds later, at most 3 times; after a positive sleep answer only the refused actions are repeated. A refused direct voice command does not start the 30-minute manual hold. `GET /v1/speech` marks each utterance with `delivered`.
- A direct command is refused if the last snapshot is older than 120 seconds.
- Cleaning follows the presentation scenario. The vacuum enters a room only when its occupancy is `EMPTY` with current evidence; `OCCUPIED`, `UNKNOWN`, and stale `EMPTY` all count as not empty. When the vacuum is called back to the dock, the rooms still in its list (for example only room1, after room2 was finished) are kept as the remaining work of the same routine occurrence until a `completed` result arrives. While the vacuum is docked and a remaining room is not empty, the start is simply held (`WAIT_UNTIL_EMPTY` in the decision record) without asking the LLM again; when the room is confirmed empty, only the remaining rooms are started. There is no timeout, no reordering of rooms, and no quiet cleaning mode. Rooms the vacuum finishes on its own (it drops them from `target_room_ids`, or stops cleaning without being called back) are recorded as done.
- What the simulator and World Model must send and accept for this flow (vacuum states, command and result formats, timing at t1) is in [`docs/simulator-alignment.md`](docs/simulator-alignment.md).

Voice
- Replies to the sleep question count as yes or no only when they are short and clear ("응", "네", "아니", "응 잘게"). Questions, mixed answers, and "어" are treated as ambiguous, which leaves lights and curtains unchanged. Replies are accepted only from the Node and room the question was sent to, and only while the person is still in that room.
- A direct command is carried out only when the whole sentence is one supported command: device (불/조명/전등, 커튼, 에어컨) + action (켜, 꺼, 틀어, 열어, 닫아, 쳐) + optional imperative ending, for example "불 꺼 줘", "에어컨 켜 주세요", "커튼 닫아 줘". "불 켜줘?" (a question mark added by the recognizer) is accepted. Questions about how to do something, negations ("불 켜지 마", "커튼 열지 않아도 돼"), and sentences with several actions ("불 끄고 켜줘") are not partly executed; the Node asks the resident to say it again. Direct commands need a recognition confidence of at least 0.4 (replies 0.2).
- Voice messages with the same `(node_id, event_id)` are handled once, live messages older than 30 seconds are ignored, and an MQTT message whose topic room differs from its `room_id` is dropped. **Over MQTT, `event_id` and `timestamp` are required.** The HTTP test inputs (`POST /v1/voice/reply`, `/v1/voice/command`) may omit them; those messages then skip the duplicate and age checks.
- The reply deadline is speaking time + `listen_seconds` + 2 s + 8 s allowance for a Node that queues the question behind another conversation.
- MQTT callbacks only validate and queue messages. Replies and direct commands are handled by two separate worker threads, so a direct command is handled even while a reply is waiting for the LLM, and direct commands keep their arrival order. When the LLM answers later, the automatic plan is recomputed and does not overwrite the direct command. Subscriptions and publishes use QoS 1.

## Values read from the World Model (per agent)

| Agent | WorldSnapshot fields read | Values remembered by the Orchestrator |
|---|---|---|
| Cleaning | `routines[]` (occurrence, room list = cleaning order, `due`, deadline), vacuum `state` (`status`, `target_room_ids` = remaining rooms in order) / `capabilities` / `online` / `manual_override`, `rooms[].room_type` | Last cleaning time per room, occupied time since the last cleaning, rooms done and rooms remaining per routine occurrence |
| Noise | `rooms[].occupancy`, `people[].activity` (label, confirmed), `profile_id`, `profiles[].quiet_rest/quiet_meeting`, `room_influence`, washer / vacuum / purifier state and mode | Devices whose mode was changed for quiet protection, and the rooms that caused it |
| Temperature | `people[]` in the AC's room (`profile_id`, `position`), `profiles[].preferred_min/max_c`, `rooms[].temperature_c`, AC `state` / `capabilities.temperature` / `airflow_target` | — |
| Lighting | `people[].activity` (resting, confirmed, stable_for_s), `rooms[].light`, light and curtain state, `nodes[].supports_speak` | Rest episodes and question state |

Field definitions are in [`orchestrator/contract.py`](orchestrator/contract.py), and a full example is [`examples/snapshot_t2.json`](examples/snapshot_t2.json).

## Agent models

All models use scikit-learn (version pinned to 1.9.1 in the EC2 deployment, the same as training). Each model file is 1–115 KB and predicts one row in a few milliseconds on a CPU. If a model file is missing, the agent uses its rule baseline.

| Agent | What the model predicts | Chosen model | Validation (CV) | Test | Rule baseline (test) | How it is used |
|---|---|---|---|---|---|---|
| Cleaning | Cleaning need per room, 0–1 (trained on the simulator's hidden dust level; not a measured contamination value) | Degree-2 polynomial features + Ridge regression (`poly2_linear`) | MAE 0.0658 ± 0.0051 | MAE 0.0709 | MAE 0.3025 | Evidence the LLM sees in a conflict (`urgency:room`). The cleaning order itself comes from the routine |
| Noise | Disturbance probability per (device mode, room) | MLP classifier, 64-32 hidden units (`mlp`) | log loss 0.4854 ± 0.0070 | log loss 0.4833 | log loss 0.5419 | 0.5 or higher → propose low-noise mode for the washer or purifier |
| Temperature | Thermal sensation (+ too warm / − too cool) per (person, set temperature) | ElasticNet linear regression (`linear_elasticnet`) | MAE 0.3681 ± 0.0590 | MAE 0.3968 | MAE 0.7003 | Set temperature that minimizes the sum of squared sensations of the people in the room |
| Lighting | Sleep-intent probability of a resting person | HistGradientBoosting classifier (`hist_gradient_boosting`) | log loss 0.2289 ± 0.0091 | log loss 0.2493 | log loss 0.5200 | 0.3 or higher → ask whether the person is going to sleep |

Training data comes from a household simulator ([`dataset/simulate.py`](dataset/simulate.py)). It builds the same WorldSnapshot objects and uses the same feature functions ([`orchestrator/features.py`](orchestrator/features.py)) as the running service, and labels come only from the simulator's hidden state. Rows are taken every 15 simulated minutes; the default data set is 32 households × 28 days (seed 7). Households 0–23 are used for training and 24–31 for testing, so no household appears in both. Models are compared by 4-fold household-level cross-validation (GroupKFold) inside the training households; the test households are used only to report results. Every model has the same preprocessing (median imputation with missing-value indicators, then standardization).

The chosen model for each agent is the candidate with the best cross-validation score among nine model families (linear, L2, ElasticNet, degree-2 polynomial, decision tree, random forest, extra trees, histogram gradient boosting, MLP), compared together with the rule baseline and the previous configurations. The full comparison — every candidate's validation, training and test metrics, fit time, file size and prediction time — is in [`docs/model-selection.md`](docs/model-selection.md), and `python -m dataset.compare` reproduces it. Metrics of the shipped models and library versions are in [`models/model_card.json`](models/model_card.json). **These are simulated data, so the metrics do not indicate accuracy in a real home.** A model file that is broken or was trained with a different feature order is ignored, and the agent falls back to its rule.

## Output formats

| Message | Format | Example |
|---|---|---|
| Agent proposal | `AgentProposal`: actions, restrictions, questions, scores, reasons | `proposals` in [`decision_t1.json`](examples/scenario/decision_t1.json) |
| Decision record | `Decision`: proposals, accepted actions, conflicts / options / choices, commands, rejections, speech | [`examples/scenario/`](examples/scenario/) |
| Device command | `DeviceCommand`: command_id, device_id, action, params, reason_codes | Action names are the nine defined in the contract |
| Text to speak | `SpeakCommand` (eyear-node voice format; Node schema 0.1 and 0.2 are both accepted) | `"효창님, 주무실 건가요?"` (Korean speech) |
| LLM output | `LlmSelection`: choices[{conflict_id, option_id, reason}], summary | |

All JSON Schemas are available from the server at `GET /v1/schemas`. Definitions are in [`orchestrator/schemas.py`](orchestrator/schemas.py).

## Interfaces

| Direction | Route |
|---|---|
| World Model → Orchestrator | `POST /v2/world/sessions` (session registration) → `POST /v2/world/snapshots` (202 / 409 / 422) |
| Device result → Orchestrator | `POST /v2/world/device-results` |
| Node ↔ Orchestrator | MQTT `eyear/v0/{room_id}/speak`, `.../voice/reply`, `.../voice/command` (HTTP alternative: `POST /v1/voice/reply`, `/v1/voice/command`) |
| Orchestrator → device | MQTT `eyear/v0/device/{device_id}/command` (when `DEVICE_TRANSPORT=mqtt`; the default is mock) |
| App → Orchestrator | `POST /v1/control` {`action`: pause \| resume \| reset} |
| Orchestrator → app | `GET /v1/decisions`, `GET /v1/status`, `GET /v1/speech` |

## Running

Python 3.11 or later. Create the virtual environment in `.venv` inside the repository (it is excluded from git).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Copy `.env.example` to `.env` and fill in `OPENAI_API_KEY` to enable LLM arbitration (default model `gpt-6-luna`, reasoning effort `low`). Without a key, only the deterministic choice is used.

```bash
python -m orchestrator.demo                  # replay the demo scenario t0–t7 (no network)
python -m orchestrator.demo --llm            # let the LLM choose in conflicts
python -m orchestrator.demo --reply none     # no answer to the sleep question
python -m dataset.train                      # generate data and train the 4 models (about 2 min)
python -m dataset.compare                    # compare all candidates, results in runs/compare/ (about 12 min)
python -m orchestrator.server                # http://127.0.0.1:8765, docs at /docs
pytest                                       # tests
```

Settings come from `.env` or the environment: `MQTT_HOST`, `MQTT_PORT` (Node voice and device commands; empty = HTTP only), `DEVICE_TRANSPORT` (`mock` completes commands immediately, `mqtt` publishes them to the appliance simulator), `TRACE_PATH` (decision log). The server address is set with the `HOST` and `PORT` environment variables (default `127.0.0.1:8765`). In the EC2 deployment the Orchestrator runs with `DEVICE_TRANSPORT=mqtt` against the broker's internal port.

If the model files cannot be loaded because of a different scikit-learn version, recreate them with `python -m dataset.train`.

## Folders

```text
orchestrator/   contract.py (input contract)  schemas.py (output formats)  features.py  agents.py  central.py
                voice.py  llm.py  server.py  config.py  fixtures.py (snapshot builder, scenario)  demo.py
dataset/        simulate.py (household simulator)  train.py (training and evaluation)
                compare.py (candidate comparison)  samples/ (200 rows per table)
models/         the 4 trained models and model_card.json
examples/       snapshot_t2.json (contract example), scenario/ (t0–t7 input snapshots and decision records)
docs/           simulator-alignment.md (Korean: vacuum states, commands and results the simulator must match)
                model-selection.md (candidate comparison and model choice)  model-selection/ (raw results)
tests/
```

## Limitations

- The HTTP API and the Orchestrator's MQTT connection have no authentication. On the EC2 server the Orchestrator listens only on localhost and uses the broker's internal port, which is not reachable from outside.
- The agent models are trained on simulated households (see above); their metrics do not show accuracy in a real home.
- Appliances are simulated. Device commands follow the action names in the contract, not the LG ThinQ API.
- The app does not yet call `/v1/control` or display `/v1/decisions`.
