# Testing Models with dbt

## Generic tests
dbt ships four built-in generic tests that you attach to columns in a YAML file. The unique test checks a column has no duplicates, not_null checks that a column contains no null values, accepted_values restricts a column to an allowed list, and relationships verifies referential integrity against another model. These cover most primary key and foreign key problems.

## Singular tests
A singular test is a SQL file in the tests folder that returns the rows violating a business rule. If the query returns any rows, the test fails. Use singular tests for logic that spans columns, such as shipped_date must not be earlier than order_date.

## Severity and thresholds
Tests can be set to warn instead of error, and can use a failure threshold so a few bad rows warn while many bad rows fail the build. This keeps noisy checks from blocking deploys while still surfacing the problem.

## Source freshness
dbt can check how recently a source table received data using a loaded_at timestamp column. You declare a warn_after and error_after window, and the freshness command fails when the newest record is older than the limit. This catches a stalled upstream load that row-level tests would miss.

## Where tests run
Run tests in CI on every pull request and again after each production run, so bad data is caught before dashboards read it.
