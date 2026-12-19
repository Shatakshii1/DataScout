# Schema Evolution and Compatibility

## Why schemas change
Producers add fields, rename columns, and change types over time. Without rules, a change deployed by one team silently breaks every downstream consumer. A schema registry stores each version of a schema and rejects changes that violate the configured compatibility mode.

## Compatibility modes
Backward compatible means consumers using the new schema can still read data written with the old schema. Forward compatible means consumers on the old schema can read data written with the new one. Full compatibility requires both. Choose backward compatibility when you upgrade consumers first, and forward compatibility when you upgrade producers first.

## Safe and unsafe changes
Adding an optional field with a default value is safe under most modes: old readers ignore it and new readers fill the default. Removing a required field, renaming a field, or changing a type from integer to string is a breaking change. To rename a field safely, add the new field, dual-write both for a deprecation period, migrate consumers, and only then remove the old one.

## Automatic evolution
A pipeline can detect schema drift at ingest time and either evolve the target table automatically for additive changes or route the offending records to a quarantine for review.
