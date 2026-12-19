# Kafka Delivery Semantics

## The three guarantees
At-most-once delivery means a message may be lost but is never processed twice; the consumer commits its offset before doing the work. At-least-once means nothing is lost but duplicates are possible; the consumer commits its offset only after the work succeeds, so a crash causes a re-read. Exactly-once means every message affects the result one time, even across retries and failures.

## Idempotent producers
When a producer retries after a network timeout, the broker may already have written the first attempt. Enabling the idempotent producer attaches a producer id and sequence number to each batch so the broker discards duplicates from retries. This removes duplicate writes caused by producer retries within a single partition and session.

## Transactions
Kafka transactions let a stream processor atomically consume input, produce output, and commit offsets together. Consumers that read with read_committed isolation never see aborted writes. Exactly-once is only guaranteed inside Kafka; an external database sink still needs its own idempotent writes, such as an upsert keyed on a unique event id.

## Practical advice
Most pipelines choose at-least-once plus idempotent sinks. It is simpler than transactions and survives consumer crashes. Always key your writes on a stable event id so reprocessing is harmless.
