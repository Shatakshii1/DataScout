# Data Quality Monitoring

## The five checks
Freshness asks whether data arrived on time. Volume asks whether the row count is within the expected range; a sudden drop often means a broken upstream extract. Schema asks whether columns and types match expectations. Distribution asks whether values, such as null rate or averages, have shifted. Integrity asks whether keys are unique and references resolve.

## Service level objectives
Define a service level objective for each important table, for example ninety-nine percent of daily loads complete within thirty minutes of the scheduled time. Track how often you meet the target so reliability becomes a measurable number rather than a feeling.

## Alerting without noise
Alert on symptoms that need a human, and route low-severity issues to a dashboard. Use thresholds based on historical variation, such as a row count more than three standard deviations below the weekly average, instead of fixed numbers. Include the failing check, the affected table, and a link to the run in every alert.

## Fail fast with quarantine
Validate records as they enter the pipeline. Quarantine bad rows with the reason they failed instead of dropping them, so you can fix the root cause and reprocess. Add automated SQL tests for nulls, duplicates, and referential integrity before downstream analytics read the data.
