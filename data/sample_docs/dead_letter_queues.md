# Dead Letter Queues

## The poison message problem
A poison message is a record that fails processing every time, for example malformed JSON or a value that violates a constraint. If the consumer retries forever, one bad record blocks the entire partition. If it drops the record silently, data is lost without anyone noticing.

## The pattern
Retry transient failures a few times with exponential backoff. After the retry budget is exhausted, move the record to a dead letter queue (DLQ) together with the error message, the original topic and offset, a timestamp, and the schema version. Processing then continues with the next record, so the pipeline never stalls.

## Storing and replaying
A DLQ can be a separate topic or a database table. A table backed by PostgreSQL makes failures easy to query and fix. After you fix the bug or the data, replay the failed records back into the main pipeline. Replay only works safely if downstream writes are idempotent.

## Monitoring
Alert on DLQ depth and on the rate of new dead letters. A sudden spike usually signals an upstream schema change or a bad deployment rather than random corruption. Review and clear the queue on a schedule so it does not become a graveyard.
