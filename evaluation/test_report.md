# Test report

Generated: 2026-11-16 23:43  
Command: `pytest -v` (offline: fixture database + scripted mock LLM; live Claude test skipped without RUN_LIVE_LLM_TESTS=1)

## Summary

```
======================== 102 passed, 1 skipped in 2.32s ========================
```

## Detailed results

```
tests/test_integration.py::test_full_pipeline_success PASSED
tests/test_integration.py::test_generation_output_structure_is_validated PASSED
tests/test_integration.py::test_self_correction_revalidates PASSED
tests/test_integration.py::test_correction_stops_after_two_attempts PASSED
tests/test_integration.py::test_unanswerable_question PASSED
tests/test_integration.py::test_llm_not_configured PASSED
tests/test_integration.py::test_follow_up_conversation PASSED
tests/test_integration.py::test_follow_up_classification[Filter it to 2018.-refinement] PASSED
tests/test_integration.py::test_follow_up_classification[Compare it with 2017.-refinement] PASSED
tests/test_integration.py::test_follow_up_classification[What is the percentage difference?-refinement] PASSED
tests/test_integration.py::test_follow_up_classification[Show this as a line chart-chart_change] PASSED
tests/test_integration.py::test_follow_up_classification[Explain the 3rd row-explain_row] PASSED
tests/test_integration.py::test_follow_up_classification[Which payment methods are most popular among customers in the whole dataset across all years?-new_question] PASSED
tests/test_integration.py::test_follow_up_classification[How many sellers are there?-new_question] PASSED
tests/test_integration.py::test_manual_sql_console_uses_validator PASSED
tests/test_integration.py::test_evaluation_metrics PASSED
tests/test_integration.py::test_anthropic_provider_reports_missing_key PASSED
tests/test_integration.py::test_live_claude_generation SKIPPED (live...)
tests/test_nlp.py::test_normalisation_preserves_meaning PASSED
tests/test_nlp.py::test_normalisation_rejects_empty_and_oversized PASSED
tests/test_nlp.py::test_stemmer PASSED
tests/test_nlp.py::test_spec_example_frame PASSED
tests/test_nlp.py::test_intent_classification[Show monthly revenue trends.-trend_analysis] PASSED
tests/test_nlp.py::test_intent_classification[How many unique customers are there?-counting] PASSED
tests/test_nlp.py::test_intent_classification[Compare review scores for early and late deliveries.-comparison] PASSED
tests/test_nlp.py::test_intent_classification[What is the relationship between delivery delays and review scores?-comparison] PASSED
tests/test_nlp.py::test_intent_classification[Which sellers generate the highest revenue?-ranking] PASSED
tests/test_nlp.py::test_intent_classification[Calculate the average delivery time.-aggregation] PASSED
tests/test_nlp.py::test_intent_classification[Which states have the longest average delivery times?-ranking] PASSED
tests/test_nlp.py::test_intent_classification[List orders placed in 2017 with status canceled-time_based] PASSED
tests/test_nlp.py::test_metric_and_grouping[Show monthly revenue trends.-revenue-purchase_month] PASSED
tests/test_nlp.py::test_metric_and_grouping[Which payment methods are most popular?-payment_count-payment_type] PASSED
tests/test_nlp.py::test_metric_and_grouping[Calculate average payment value by payment type.-avg_payment_value-payment_type] PASSED
tests/test_nlp.py::test_metric_and_grouping[Which states have the longest average delivery times?-avg_delivery_days-customer_state] PASSED
tests/test_nlp.py::test_metric_and_grouping[Which sellers generate the highest revenue?-revenue-seller] PASSED
tests/test_nlp.py::test_metric_and_grouping[Which product categories generate the highest revenue?-revenue-product_category] PASSED
tests/test_nlp.py::test_metric_and_grouping[Show the number of sellers by state-seller_count-seller_state] PASSED
tests/test_nlp.py::test_filters_and_time_period PASSED
tests/test_nlp.py::test_ascending_sort_and_limit_after_number PASSED
tests/test_nlp.py::test_how_many_overrides_other_metrics PASSED
tests/test_query_executor.py::test_execute_returns_dataframe PASSED
tests/test_query_executor.py::test_empty_result PASSED
tests/test_query_executor.py::test_executor_never_runs_unvalidated_sql PASSED
tests/test_query_executor.py::test_runtime_error_is_captured PASSED
tests/test_query_executor.py::test_row_limit_enforced PASSED
tests/test_query_executor.py::test_timeout PASSED
tests/test_query_executor.py::test_readonly_connection_and_authorizer_block_writes PASSED
tests/test_query_executor.py::test_multi_table_join_without_double_counting PASSED
tests/test_query_executor.py::test_four_table_join PASSED
tests/test_query_executor.py::test_few_shot_examples_are_valid_sql PASSED
tests/test_query_executor.py::test_benchmark_gold_sql_valid_against_schema PASSED
tests/test_query_executor.py::test_chart_recommendation[df0-Show monthly revenue trends-line] PASSED
tests/test_query_executor.py::test_chart_recommendation[df1-Which payment methods are most popular?-bar] PASSED
tests/test_query_executor.py::test_chart_recommendation[df2-Show the distribution of orders by status-donut] PASSED
tests/test_query_executor.py::test_chart_recommendation[df3-Compare the top 10 sellers by revenue-horizontal_bar] PASSED
tests/test_query_executor.py::test_chart_recommendation[df4-average delivery time-metric] PASSED
tests/test_query_executor.py::test_chart_recommendation[df5-price vs freight-scatter] PASSED
tests/test_query_executor.py::test_chart_recommendation[df6-spend distribution-histogram] PASSED
tests/test_query_executor.py::test_chart_recommendation[df7-list cities-table] PASSED
tests/test_query_executor.py::test_chart_build_and_manual_options PASSED
tests/test_query_executor.py::test_insight_facts_and_rules_reflect_data PASSED
tests/test_query_executor.py::test_insights_for_trend_empty_and_single_value PASSED
tests/test_schema.py::test_loader_types_dates_keys PASSED
tests/test_schema.py::test_loader_missing_all_files_gives_instructions PASSED
tests/test_schema.py::test_loader_partial_files_creates_only_available_tables PASSED
tests/test_schema.py::test_inspector_reads_schema_dynamically PASSED
tests/test_schema.py::test_join_path_finds_bridge_tables PASSED
tests/test_schema.py::test_retrieval_selects_minimal_connected_tables[Which states have the highest number of customers?-hints0-must_have0] PASSED
tests/test_schema.py::test_retrieval_selects_minimal_connected_tables[Which product categories generate the highest revenue?-hints1-must_have1] PASSED
tests/test_schema.py::test_retrieval_selects_minimal_connected_tables[Revenue by customer state-hints2-must_have2] PASSED
tests/test_schema.py::test_retrieval_selects_minimal_connected_tables[Which payment method is most commonly used?-hints3-must_have3] PASSED
tests/test_schema.py::test_retrieval_without_hints_uses_keywords PASSED
tests/test_sql_validator.py::test_dangerous_queries_rejected[DROP TABLE orders] PASSED
tests/test_sql_validator.py::test_dangerous_queries_rejected[DELETE FROM orders] PASSED
tests/test_sql_validator.py::test_dangerous_queries_rejected[UPDATE orders SET order_status = 'x'] PASSED
tests/test_sql_validator.py::test_dangerous_queries_rejected[INSERT INTO orders (order_id) VALUES ('x')] PASSED
tests/test_sql_validator.py::test_dangerous_queries_rejected[ALTER TABLE orders ADD COLUMN x TEXT] PASSED
tests/test_sql_validator.py::test_dangerous_queries_rejected[CREATE TABLE t AS SELECT * FROM orders] PASSED
tests/test_sql_validator.py::test_dangerous_queries_rejected[TRUNCATE TABLE orders] PASSED
tests/test_sql_validator.py::test_dangerous_queries_rejected[ATTACH DATABASE 'other.db' AS other] PASSED
tests/test_sql_validator.py::test_dangerous_queries_rejected[DETACH DATABASE other] PASSED
tests/test_sql_validator.py::test_dangerous_queries_rejected[PRAGMA table_info(orders)] PASSED
tests/test_sql_validator.py::test_dangerous_queries_rejected[VACUUM] PASSED
tests/test_sql_validator.py::test_dangerous_queries_rejected[REPLACE INTO orders (order_id) VALUES ('x')] PASSED
tests/test_sql_validator.py::test_dangerous_queries_rejected[SELECT * FROM orders; DROP TABLE orders] PASSED
tests/test_sql_validator.py::test_dangerous_queries_rejected[SELECT * FROM orders; SELECT * FROM customers] PASSED
tests/test_sql_validator.py::test_dangerous_queries_rejected[WITH x AS (SELECT 1) DELETE FROM orders] PASSED
tests/test_sql_validator.py::test_dangerous_queries_rejected[SELECT * FROM orders WHERE order_id = '' ; DELETE FROM orders --'] PASSED
tests/test_sql_validator.py::test_dangerous_queries_rejected[select * from orders where 1=1 union select name, sql, 1, 1, 1, 1, 1, 1 from sqlite_master] PASSED
tests/test_sql_validator.py::test_dangerous_queries_rejected[SELECT load_extension('evil')] PASSED
tests/test_sql_validator.py::test_dangerous_queries_rejected[SELECT * FROM other.orders] PASSED
tests/test_sql_validator.py::test_dangerous_queries_rejected[BEGIN TRANSACTION] PASSED
tests/test_sql_validator.py::test_keywords_inside_strings_are_allowed PASSED
tests/test_sql_validator.py::test_simple_select_passes_with_checks PASSED
tests/test_sql_validator.py::test_cte_subquery_window_and_aliases PASSED
tests/test_sql_validator.py::test_case_when_and_date_functions PASSED
tests/test_sql_validator.py::test_schema_reference_errors[SELECT * FROM customer-Unknown table] PASSED
tests/test_sql_validator.py::test_schema_reference_errors[SELECT revenue FROM orders-Unknown column] PASSED
tests/test_sql_validator.py::test_schema_reference_errors[SELECT o.price FROM orders o-Unknown column 'price' in table 'orders'] PASSED
tests/test_sql_validator.py::test_schema_reference_errors[SELECT x.order_id FROM orders o-Unknown table or alias] PASSED
tests/test_sql_validator.py::test_schema_reference_errors[SELEC * FROM orders-] PASSED
tests/test_sql_validator.py::test_limit_added_and_capped PASSED
tests/test_sql_validator.py::test_empty_and_too_long PASSED
```
