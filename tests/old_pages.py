"""Old tests that pin pages of 0.4.

These tests either expect the old pages or read old guide topics that still name commands moved to plugins.
Wave C removes the obsolete cases and this file when it removes the old commands and topics.

Until then each is expected to fail, so that a failure in the suite is news. One of them that passes shows as an
unexpected pass. A name with no `[...]` stands for every case of that test.
"""

REASON = "pins a page or command of 0.4 until wave C removes the old pages and topics"

EXAMPLE = "tests/integrations/test_runner_example.py::"  # the old integration example: 36 cases of these tests

PINS = frozenset({
    "tests/eval/test_eval_end_to_end.py::test_every_eval_command_the_guide_and_the_readme_show_parses[README.md-6]",
    "tests/harness_runs/test_hr_check_cli.py::test_the_readme_lists_the_command_as_experimental",
    "tests/integrations/test_runner_cli.py::test_the_guide_says_the_gate_on_its_own_reads_an_outage_as_a_rejection",
    "tests/plugin_eval/test_pe_docs.py::test_the_readme_has_the_section_and_links_the_page",
    "tests/skill/test_skill_guide.py::test_every_guide_call_in_the_skill_and_the_guides_names_a_topic",
    "tests/skill/test_skill_guide.py::test_the_skill_sends_each_job_to_its_guide_and_lists_them_with_guide_alone",
    "tests/skill/test_skill_lint.py::test_every_command_shown_parses[README.md]",
    "tests/skill/test_skill_lint.py::test_every_command_shown_parses[loopmath]",
    # The old guide topics still name the moved onboard command until cut-commands removes the topics.
    "tests/skill/test_skill_lint.py::test_every_command_shown_parses[onboard]",
    "tests/skill/test_skill_lint.py::test_every_command_shown_parses[reference]",
    "tests/skill/test_skill_lint.py::test_every_flag_the_skill_or_a_guide_uses_is_in_the_reference",
    "tests/skill/test_skill_lint.py::test_target_examples_reach_the_parser_intact",
    "tests/store/test_v027_outcome_rule.py::test_the_help_and_the_readme_name_the_review_rule_and_its_undo",
    "tests/test_v027_small_fixes.py::test_the_readme_names_config_unset_beside_config_set",
    "tests/test_v027_small_fixes.py::test_the_window_rule_says_how_its_exceptions_count",
    "tests/test_v031_help_labels.py::test_readme_marks_the_four_experimental_and_drops_the_hidden",
}) | {EXAMPLE + name for name in (
    "test_a_json_block_is_a_row_of_the_example_log",
    "test_a_judge_that_sent_nothing_leaves_the_score_null",
    "test_a_python_block_compiles",
    "test_a_restart_after_a_killed_run_adds_no_second_row",
    "test_a_result_file_stays_in_the_results_folder_whatever_the_job_is_called",
    "test_a_run_met_twice_in_one_pass_is_written_once",
    "test_an_output_block_is_the_output_of_the_command_above_it",
    "test_each_run_the_guide_describes_has_the_row_it_describes",
    "test_every_command_in_the_guide_runs",
    "test_every_loopmath_command_named_parses",
    "test_rows_check_passes_on_the_example_log",
    "test_running_the_adapter_again_adds_nothing",
    "test_the_adapter_reads_a_log_whose_rows_have_no_id",
    "test_the_digest_covers_the_whole_config",
    "test_the_example_is_made_up_and_plain",
    "test_the_example_log_is_what_the_commands_write_byte_for_byte",
    "test_the_gate_reads_the_example_as_the_guide_says",
    "test_the_guide_lists_the_end_of_every_problem",
    "test_the_json_output_is_one_object",
    "test_the_loop_adopts_a_clear_gain",
    "test_the_loop_is_short_and_knows_no_statistics",
    "test_the_loop_rejects_a_candidate_that_gains_nothing",
    "test_the_refusal_shown_is_what_a_changed_build_gives",
    "test_the_two_runs_of_a_pair_start_close_in_time",
    "test_two_batches_share_a_results_folder",
)}


def pins(nodeid: str) -> bool:
    """Whether a test is one of them."""
    return nodeid in PINS or nodeid.split("[")[0] in PINS
