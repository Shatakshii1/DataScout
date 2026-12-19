# Idempotent Orchestration and Backfills

## Idempotent tasks
A task is idempotent if running it twice produces the same final state as running it once. This matters because orchestrators retry failed tasks and operators rerun them by hand. Make tasks idempotent by overwriting a partition instead of appending, by using MERGE or upsert statements keyed on a unique id, and by writing output to a temporary location before an atomic swap.

## Partitioned runs
Parameterize each run by a logical date or partition key rather than by the current wall-clock time. A run for the 2024-03-01 partition then always reads and writes the same slice of data, no matter when it executes.

## Backfills
To backfill history, run the same idempotent job over a range of past partitions. Because each run replaces its own partition, a backfill cannot create duplicate rows, and you can rerun any failed day safely. Limit concurrency so a large backfill does not overwhelm the source system.

## Asset-based orchestration
Tools such as Dagster model pipelines as software-defined assets with explicit dependencies. The orchestrator knows which assets are stale and can rematerialize only what changed, which pairs naturally with partitioned, idempotent jobs.
