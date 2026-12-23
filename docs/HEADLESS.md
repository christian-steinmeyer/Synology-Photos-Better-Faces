# Headless deployment — Synology Photos Better Faces

No companion UI, ports, reverse proxy, or login. Recognition uses the upstream Synopticon sync, detection, embeddings, and clustering engine. Only native Synology Photos People albums are used for reviewing newly discovered people and optional identity disagreements.

## Choosing an image for the NAS

Each [Better Faces release](https://github.com/christian-steinmeyer/Synology-Photos-Better-Faces/releases)
includes a Compose `image` line and the GHCR digest. A release named
`spbf-1.0.0`, for example, uses
`ghcr.io/christian-steinmeyer/synology-photos-better-faces:1.0.0`.
A version pin keeps the NAS on that release until its image reference changes.
`:latest` follows releases. The existing `:cpu` tag follows successful CPU
builds on `main`, including builds without a release. All three are CPU images.

Better Faces versions are independent of Synopticon versions. On `main`,
semantic-release treats fixes as patches, features as minor releases and
breaking changes as major releases. A GitHub **Sync fork** merge from
`fdebijl:main` contributes one release note. The largest change across the
imported conventional commits, the Synopticon version increase in
`pyproject.toml`, and Better Faces commits determines the bump. For example,
a Synopticon update from 0.29.0 to 0.30.0 triggers at least a minor release.
Documentation alone leaves the release version unchanged.

## Configure and deploy

1. On your Disk Station, open Container Manager, create a new Project and choose a project folder on persistent storage, e.g. /volume1/docker/better-faces.
2. Copy the YAML from deploy/compose.yaml into the project YAML editor (or import the single Compose file).
3. Replace the NAS URL, usernames, passwords and account roster directly in the YAML. Remove or add account entries as needed. One account may specify both personal and shared; shared must occur only once.
4. Build/start the project and check its logs. The first start downloads the pinned SCRFD and ArcFace model weights automatically, then syncs and processes the library. This needs outbound HTTPS to GitHub, but inference and photos remain local.
5. The project folder needs only data/ and models/ persistent directories; the Compose file is the only configuration. No .env, TOML or accounts.json required.

All upstream settings can be overridden with SYNOPTICON_<SECTION>__<KEY> variables. Lists are JSON strings. SYNOPTICON_CONFIG=/dev/null selects an empty TOML source using upstream configuration support. The headless image does not include a .env file. Keep the live Compose file private; DSM/Docker administrators can inspect container environment variables. For passwords containing dollar signs, escape each dollar as two dollar signs in Compose. Use a DSM account with the appropriate Photos permissions and keep 2FA enabled; per-account otp_env can reference a temporary code during initial authorization if needed.

The account roster contains password environment variable names, not passwords.
Each account has independent sessions, person IDs and database at data/<account-id>/synopticon.db.
Its processes receive only its own password and code, as SYNOPTICON_NAS__PASSWORD and SYNOPTICON_NAS__OTP_CODE;
no subprocess sees the roster's password and code variables or SPBF_ACCOUNTS_JSON.
Models are shared in models/.

The initial pass uses SPBF_EXTRACT_LIMIT=0 (all pending photos). Set a positive value to bound each cycle. SPBF_DOWNLOAD_MODELS=false disables automatic bootstrap; in that case you must provision core models first. Optional YOLO, AdaFace and MagFace weights may be installed separately; the pipeline can run with core models alone. Check model-weight license terms before use.

## Resource sizing

The Compose file contains illustrative limits, not hardware requirements. Adjust
them to your Disk Station and other running services.

- **CPU:** `cpus` limits CPU time in logical-core equivalents. Keep capacity
  available for DSM and other containers. Adjust
  `SYNOPTICON_INFERENCE__INTRA_OP_THREADS` to match the CPU allocation.
- **RAM:** `mem_limit` caps container memory, not reserved memory. The required
  memory depends on model selection, photo sizes and library size (especially
  during clustering). Start conservatively, monitor actual usage in Container
  Manager, and raise the limit if needed, without starving DSM. Reducing
  `SYNOPTICON_INFERENCE__BATCH_SIZE` may reduce inference memory use.
- **Storage:** `SYNOPTICON_STORAGE__ORIGINALS_CACHE_GB` is the originals cache
  budget per account, not the total storage footprint. The persistent volumes
  also contain embeddings, face crops, metadata, and model weights. Allow
  additional space and back up the data volume.
- **Workload:** Set a positive `SPBF_EXTRACT_LIMIT` to bound extraction work
  per space per cycle; `0` processes all pending photos. It does not impose a
  limit on clustering memory or the size of the metadata synchronization.

## One headless cycle

After sync and extraction, the writer uses the current embeddings and settings
to check existing labels across the account. It processes identity disagreements
and outliers before matching new detections. Cleanup and new annotations share
one write budget per space. Each space retains its own people and groups.

Only a unique matching native box on a listed, named person can supply a label.
Photo-only tags, ambiguous boxes, YOLO-only detections and scores below the
higher of 0.50 and the configured SCRFD threshold are excluded. A weak score
does not authorize deletion. The headless cycle never deletes an annotation.

The writer refreshes affected photos and removes disputed and staged faces
from the matching graph, even if cleanup was skipped or failed. It reuses the
neighbor search without another photo scan. Only freshly computed proposals
can run. Superseded pending suggestions no longer block a new match. Revalidated
claims retain their retry history, and hidden decisions still suppress proposals.

## Existing annotation evidence

`SYNOPTICON_DETECTION__VALIDATE_ANNOTATIONS` defaults to false. When enabled,
Synopticon assesses existing boxes during extraction. The headless preview's
`non_faces` section lists withheld annotations, including boxes without local
detections. Each entry identifies the photo, native face, person, box and
visual evidence. A current high-confidence non-face can appear as a
`removal_candidate`. Removal is blocked even with writes enabled.

Uncertain, stale or unscanned annotations are ignored. Their associated
detections cannot vote, enter native review or resume interrupted staging.
Unrelated detections remain eligible. The preview consumes no write budget.

## Native Who's this? integration

By default SPBF_WRITE_ENABLED=false. Native review requires both SPBF_WRITE_ENABLED=true and SPBF_NATIVE_REVIEW_ENABLED=true. For new annotations, the first face in an unnamed cluster is temporarily added to an existing staging person and separated with an empty name to create a native unnamed People group. Remaining faces are added directly to that new group. A pre-existing unnamed person is automatically selected as staging if available. Otherwise add staging_person_ids to the relevant SPBF_ACCOUNTS_JSON entry, e.g. `"staging_person_ids":{"personal":12345}`.

Writes are non-atomic, but a per-face journal records intentions and results, and subsequent runs reread Synology Photos before modifying anything. Interrupted operations can temporarily leave a face in the staging group until recovery. Every write is audited.

A cluster spanning Personal and Shared Space becomes one native People group per space;
its proposal is done only once every space has finished.
SPBF_MAX_WRITES caps face write attempts, failed ones included, per space and run.
A proposal that fails is retried on later cycles with exponential backoff,
from one hour up to one week, behind fresh proposals;
other spaces and accounts keep running.
Until it succeeds, spbf-issues.json lists it as `deferred_native_proposal` with its last error.

### Unnamed review groups

Within one account database and space, non-automatic `assign` and
`low_confidence` proposals can share an unnamed group across runs. They must
predict the same person, have no conflicting cluster mapping, come from
different photos and match every member at cosine ≥ 0.60 on every original
embedding model (same versions and dimensions). Missing or inconsistent
evidence keeps faces separate. This conservative review heuristic has no
effect on automatic assignment. A full group (`SPBF_MAX_GROUP_FACES`) starts
overflow in another group. `new_person` still groups by proposal and space.

The writer checks the native ID and name before reuse. A named, missing or
redirected group stops receiving faces. Interrupted writes with an ambiguous
destination need manual review. Existing groups without membership evidence
from this version stay separate.

### Existing identity disagreements

Moving an existing face **removes its current label**. This defaults to off.
Set all three switches to true to opt in for the configured accounts.

- `SPBF_WRITE_ENABLED`
- `SPBF_NATIVE_REVIEW_ENABLED`
- `SPBF_REASSIGN_REVIEW_ENABLED`

For pending `reassign` proposals the writer requires detection score ≥ 0.90,
similarity ≥ 0.60 and a lead of at least 0.10 over the current person and,
for nearest-person predictions, the runner-up. These are conservative
heuristics. Missing source evidence, conflicting predictions or cluster
mappings, and previously handled faces are skipped. The writer rereads the
photo and requires a unique box match (IoU ≥ 0.75), the original face ID,
person ID and name, and no other face already on the predicted person.

The writer calls `separate` with an empty name and checks the resulting face
and unnamed person. It never adds or deletes an annotation for this move.
Even with auto assignment enabled, the prediction only guides grouping.
The same limits and compatibility checks above apply in a separate pool.
An uncertain move is journaled and never replayed automatically.

### Outliers without a replacement identity

With both `SPBF_WRITE_ENABLED=true` and `SPBF_OUTLIER_REVIEW_ENABLED=true`,
the headless writer can remove a label from an existing face and move it
to Who’s this? Outlier review defaults to off and works independently of
automatic assignment and the other review switches.

A candidate must match a native face on a listed, named person. Its latest
cluster must meet `[crossref] min_cohesion` and must not map to that person.
A face covered by a `reassign` proposal stays out of this path.

| Setting | Default | Meaning |
| --- | ---: | --- |
| `SPBF_OUTLIER_MIN_DETECTION` | 0.95 | Minimum detection score |
| `SPBF_OUTLIER_MIN_CLUSTER_SIZE` | 3 | Minimum cluster membership |
| `SPBF_OUTLIER_MAX_SIMILARITY` | 0.20 | Exclusive ceiling on mean cosine similarity to the person's other matched faces |
| `SPBF_OUTLIER_MIN_REMAINING` | 10 | Minimum matched faces retained on the source person |

The writer checks the live person, name, face ID, box and remaining item count.
It moves the original face directly into an unnamed group without staging or
adding an annotation. Compatible members of a cluster share one group per
account and space. A full, renamed or incompatible group blocks further moves.
Identity disagreements use the shared write budget before outliers.

`calibrate-outliers` scores the thresholds offline for each account and space.
It simulates random and lookalike errors on 5% of eligible native tags and
reports how many corrupted and unchanged tags the rule selects. Unchanged
tags are treated as correct. Counts exclude live checks and write limits.
The command leaves labels and settings unchanged.

### Preview

`preview` lists every face a run would write, before any switch is on.
It computes both phases from the local database without opening a NAS session.
It projects enabled cleanup moves in memory before matching and leaves the
queue unchanged. With writes disabled, `once` also emits the preview and saves
the local clustering results.
It writes data/<account-id>/spbf-preview-<space>.json, one entry per face:

- its proposal, photo and local face;
- `mode`: `auto_assign`, `unnamed_group`, `reassign_review` or `outlier_review`;
- `source` gives the original person and native face IDs for a disagreement or outlier;
- `target`: a person, an existing unnamed group,
  or `new_group` (later proposals joining a planned group include
  `seed_review_id`). Existing targets are provisional until checked live;
- `confidence` and the prediction route, detector, similarity floor and routing reason;
- `blocked_by`: the switches still off for its mode;
- `outcome`: `write`, or why a run would not write it:
  `write_budget`, `group_limit`, `group_limit_or_conflict`, `retry_backoff`, `no_surviving_face` or `error`.

Outcomes assume the `blocked_by` switches are on and that no write fails.
The summary counts outcomes per mode, which is also logged, and per unnamed group.

## Named group preview

The `named_groups` section evaluates current duplicate suggestions within
one account and space. Both groups need complete membership records and
at least three distinct supported photos each. Every face must agree with
its own group and the other group on average. The similarity floor is the
highest of 0.60, the merge centroid threshold and the minimum cohesion.

The proposed target needs at least two more supported photos, a lead of
at least 25% over the source, and at least as much internal agreement.
Shared photos, competing pairs and overlapping identity cleanup block a
recommendation. `fits_budget` compares the entire source with the remaining
cleanup budget and group limit. The preview reserves no writes.

Staging would remove the source label before a manual merge decision.
Native staging is blocked. Better Faces leaves both names intact.

## Calibrated automatic assignment

Automatic assignment requires the master write switch, `SPBF_AUTO_ASSIGN_ENABLED`,
`SPBF_CALIBRATION_APPROVED` and a matching similarity floor in the account's
`assignment_floors` object. Keys have the form `space:route:detector`, such as
`personal:cluster:scrfd` or `shared:nearest:scrfd`. Values are cosine similarity
thresholds from 0 to 1. The former global `SPBF_MIN_SIMILARITY` has no effect.
Missing floors and below-threshold predictions go to native review when enabled.
An isolated valid detection can receive its own unnamed group. The preview
lists weak detections and ambiguous boxes separately in `skipped_detections`.

`calibrate-routing` reports offline results per account, space, detector and
prediction method. It masks a reproducible sample of labels for people with
at least three eligible examples. Precision is the fraction of accepted
predictions matching the hidden label, or null when none qualify. Coverage is
the fraction of that detector's held-out faces accepted by the route.
Existing labels may contain mistakes. The report has no age or lookalike
labels and never enables a route.

Merge proposals and weak detections are exported to
`data/<account-id>/spbf-issues.json`. Skipped disagreements do not create
identity warnings. No automatic deletions are attempted.

## Limitations

- Synology Photos uses unofficial APIs; compatibility varies by DSM and Photos release.
- Shared Space writebacks and persistence across reindex remain unverified.
- Identity suggestions cannot be displayed as candidate names in native Who's this?.
- First start downloads the pinned core model weights unless SPBF_DOWNLOAD_MODELS=false; optional models require separate provisioning.
- The first CPU-only scan of a large library can take considerable time; later scans are incremental.
- AGPL-3.0-or-later license inherited from Synopticon.

## Operational CLI (from Container Manager / Compose)

- `docker compose run --rm better-faces accounts`: list configured DSM principals without exposing secrets.
- `docker compose run --rm better-faces check`: verify NAS API access as every configured principal.
- `docker compose run --rm better-faces once`: sync, detect, clean up eligible labels, then match new faces.
- `docker compose run --rm better-faces preview`: plan native writes per account and space (see [Preview](#preview)); reads only the local databases.
- `docker compose run --rm better-faces evaluate`: run Synopticon's label holdout evaluation separately for each user's library.
- `docker compose run --rm better-faces exec <account-id> <command> [args…]`: run one Synopticon command as one account,
  e.g. `exec user1 eval grid '{"edge_threshold":[0.5,0.55,0.6]}'`.
  Only `check`, `eval` and `report` are allowed, since none of them writes to the NAS or queues proposals;
  `recluster` is excluded because it changes the queue.
  Use `eval grid`, which runs in memory, to compare parameters.
- `docker compose up -d`: run the recurring headless scheduler.

The initial scan can run across the entire library with `SPBF_EXTRACT_LIMIT=0`.
This is resumable and CPU-limited but may require extended wall-clock time.
Set a positive limit to bound work per cycle.

Automatic assignment is always disabled until both the master write switch and calibration approval are enabled.

The container uses `docker/Dockerfile.headless`, which deliberately excludes
Synopticon's Vue frontend and FastAPI review dependencies. All configuration
is supplied directly through Compose environment variables.

## Project layout

Better Faces owns the `spbf` package in `src/spbf/` and its tests in
`tests/spbf/`. The CPU image installs this package alongside Synopticon.
Compose starts `python -m spbf.headless`. Existing Compose commands, account
directories, environment variables and databases remain the same. Custom
entrypoints that use `synopticon.headless` need the new module path.

Keep headless changes out of `src/synopticon/` and upstream tests in
`tests/unit/`. The sidecar imports Synopticon in one direction. The headless
workflows, Dockerfile, Compose configuration and this guide belong to the fork.
The PR boundary check reports changes under `src/synopticon/`. Maintainers
reserve the `upstream-sync` label for intentional upstream imports.
