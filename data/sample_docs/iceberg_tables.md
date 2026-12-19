# Apache Iceberg Tables

## What Iceberg adds
Iceberg is an open table format that sits on top of files in object storage such as Amazon S3. Instead of listing directories, a table is defined by metadata: a metadata file points to a manifest list, which points to manifest files, which track the data files. This makes reads and writes consistent and gives the table ACID transactions.

## Snapshots and time travel
Every write creates a new snapshot. Because old snapshots remain until expired, you can query a table as it looked at an earlier point in time, or roll back a bad write, by selecting a snapshot id or timestamp. Expire old snapshots regularly to reclaim storage.

## Hidden partitioning and partition evolution
Iceberg derives partition values from column transforms such as day(timestamp), so queries filter on the raw column and still prune partitions. You can change the partition scheme later without rewriting existing data; old files keep the old layout and new files use the new one.

## The small files problem
Frequent small writes, common with streaming ingestion, create many tiny files that slow queries because of per-file overhead. Compaction rewrites many small files into fewer large ones. Schedule compaction and snapshot expiry as routine table maintenance.
