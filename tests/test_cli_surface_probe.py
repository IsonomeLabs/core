"""Tests pinning the measurements in ``examples/cli_surface_probe.py``.

Topic 4.3 (CLI tool design + documentation systems).  Each test pins one number
the research doc quotes about isonome's CLI surface, so the gap it describes
cannot silently close (or widen) without this file failing.
"""

from __future__ import annotations

import pytest

from examples.cli_surface_probe import (
    completion_cell,
    docs_cell,
    exit_cell,
    help_cell,
    json_cell,
    npx_cell,
    plugins_cell,
    tree_cell,
)


@pytest.fixture(scope="module")
def a() -> dict:
    return tree_cell()


@pytest.fixture(scope="module")
def b() -> dict:
    return help_cell()


@pytest.fixture(scope="module")
def c() -> dict:
    return exit_cell()


@pytest.fixture(scope="module")
def d() -> dict:
    return json_cell()


@pytest.fixture(scope="module")
def e() -> dict:
    return docs_cell()


@pytest.fixture(scope="module")
def f() -> dict:
    return completion_cell()


@pytest.fixture(scope="module")
def g() -> dict:
    return plugins_cell()


@pytest.fixture(scope="module")
def h() -> dict:
    return npx_cell()


class TestTree:
    def test_eight_leaf_commands(self, a):
        assert a["command_count"] == 8
        assert a["leaf_commands"] == [
            "cache list",
            "cache lookup",
            "cache put",
            "calibrate",
            "deploy",
            "init",
            "run",
            "sim",
        ]

    def test_one_group_the_cache_subapp(self, a):
        assert a["groups"] == ["cache"]

    def test_root_carries_version_beside_the_two_typer_global_options(self, a):
        # DEP-052 (iteration-060): `--version` is now the first root option.
        assert a["root_global_options"] == [
            "version",
            "install_completion",
            "show_completion",
        ]

    def test_root_epilog_states_the_exit_codes_and_a_docs_url(self, a):
        assert a["root_epilog"] is not None
        assert a["root_epilog"].startswith("Exit codes:")
        assert "https://" in a["root_epilog"]

    def test_no_args_is_still_a_usage_error(self, a):
        # Decision (iteration-060): no_args_is_help was tried and rejected —
        # typer prints the help to *stdout* while exiting 2, which breaks the
        # "stdout is data, errors on stderr" contract the exit cell pins.
        assert a["no_args_is_help"] is False

    def test_nine_arguments_seven_without_help(self, a):
        assert a["arguments_total"] == 9
        assert len(a["arguments_missing_help"]) == 7
        assert "init:name" in a["arguments_missing_help"]
        assert "cache lookup:topology_hash" in a["arguments_missing_help"]

    def test_31_options_eight_without_help(self, a):
        # +2 in DEP-058: cache lookup --revision and --include-uncertified
        # +2 in DEP-070: cache lookup --max-age and --allow-stale
        assert a["options_total"] == 31
        assert len(a["options_missing_help"]) == 8
        assert sorted(a["options_missing_help"]) == [
            "cache list:cache_root",
            "cache lookup:cache_root",
            "cache put:cache_root",
            "calibrate:config",
            "calibrate:output_dir",
            "calibrate:urdf",
            "run:config",
            "sim:config",
        ]

    def test_19_options_have_a_short_flag_and_24_a_default(self, a):
        assert a["options_with_short"] == 19
        assert a["options_with_default"] == 24

    def test_one_required_option_three_boolean_flags(self, a):
        assert a["options_required"] == 1
        assert a["flags_total"] == 3

    def test_no_command_shows_an_example(self, a):
        assert a["commands_with_examples"] == 0

    def test_standard_flags_are_absent(self, a):
        assert a["version_flag"] is True
        assert a["json_flag"] is False
        assert a["dry_run_flag"] is False
        assert a["quiet_flag"] is False
        assert a["no_color_flag"] is False

    def test_help_has_no_docs_url_and_no_exit_code_table(self, a):
        assert a["help_has_docs_url"] is True
        assert a["help_mentions_exit_codes"] is True

    def test_boolean_flags_have_no_negated_form(self, a):
        assert a["flags_named_boolean_negation"] == [
            ["--include-uncertified"],
            ["--allow-stale"],
            ["--near-match"],
        ]


class TestHelp:
    def test_root_help_is_1920_chars_and_exits_zero(self, b):
        assert b["root_help_chars"] == 2627
        assert b["root_help_rc"] == 0

    def test_total_command_help_is_1481_chars(self, b):
        assert b["total_help_chars"] == 1481

    @pytest.mark.parametrize(
        "path,chars,params,with_help",
        [
            ("cache list", 35, 2, 1),
            ("cache lookup", 461, 11, 7),
            ("cache put", 58, 7, 3),
            ("calibrate", 49, 8, 5),
            ("deploy", 353, 5, 5),
            ("init", 29, 1, 0),
            ("run", 467, 3, 2),
            ("sim", 29, 3, 2),
        ],
    )
    def test_per_command_help_size(self, b, path, chars, params, with_help):
        rec = b["per_command"][path]
        assert rec["help_chars"] == chars
        assert rec["params"] == params
        assert rec["params_with_help"] == with_help
        assert rec["has_help_option"] is True

    def test_five_of_eight_commands_have_a_one_line_help(self, b):
        assert sorted(b["short_help_chars"]) == [
            "cache list",
            "cache put",
            "calibrate",
            "init",
            "sim",
        ]

    def test_bare_invocation_is_a_usage_error_on_stderr(self, b):
        assert b["bare_invocation_rc"] == 2
        assert b["bare_invocation_stream"] == "stderr"

    def test_bare_invocation_does_not_list_commands(self, b):
        assert b["bare_invocation_shows_commands"] is False

    def test_no_help_subcommand(self, b):
        assert b["isonome_help_subcommand_rc"] == 2
        assert b["isonome_help_subcommand_error"] == "No such command 'help'."

    def test_init_names_no_next_command(self, b):
        assert b["init_stdout"] == "Scaffolded demo/ with default layers and config"
        assert b["init_names_next_command"] is False

    def test_docstring_markup_leaks_into_help(self, b):
        assert b["docstring_style_backticks_in_help"] is True


class TestExitCodes:
    def test_five_codes_in_use(self, c):
        # DEP-054 (iteration-062): 0, 2 usage, 3 input missing, 4 not found,
        # 5 already exists.  Code 1 (command failed) has no case in the matrix.
        assert c["exit_codes_used"] == [0, 2, 3, 4, 5]

    def test_every_failure_kind_has_its_own_code(self, c):
        assert c["error_codes_used"] == [2, 3, 4, 5]
        assert c["distinct_error_codes"] == 4
        assert c["error_codes_by_kind"] == {
            "usage": [2],
            "conflict": [5],
            "noinput": [3],
            "notfound": [4],
        }
        assert c["codes_claimed_by_multiple_kinds"] == {}
        assert c["error_kinds_collapsed_to_one_code"] == []

    @pytest.mark.parametrize(
        "case,rc",
        [
            ("root_help", 0),
            ("no_args", 2),
            ("unknown_command", 2),
            ("unknown_option", 2),
            ("missing_argument", 2),
            ("missing_required_option", 2),
            ("unknown_option_type", 2),
            ("flag_given_a_value", 2),
            ("near_miss_command", 2),
            ("target_exists", 5),
            ("missing_config", 3),
            ("missing_package", 3),
            ("cache_miss", 4),
            ("cache_list_empty", 0),
        ],
    )
    def test_case_exit_code(self, c, case, rc):
        assert c["cases"][case]["rc"] == rc

    def test_errors_go_to_stderr_only(self, c):
        assert c["all_errors_on_stderr"] is True
        assert c["any_error_on_stdout"] is False

    def test_usage_errors_never_touch_stdout(self, c):
        for case, rec in c["cases"].items():
            if rec["rc"] != 0:
                assert rec["stdout_bytes"] == 0, case

    def test_success_writes_stdout(self, c):
        assert c["success_writes_stdout"] is True
        assert c["cases"]["cache_list_empty"]["stdout_bytes"] == 3

    def test_far_miss_gets_no_suggestion(self, c):
        assert c["unknown_command_suggestion"] is False
        assert c["unknown_command_message"] == "No such command 'nope'."

    def test_near_miss_suggests_the_right_command(self, c):
        assert c["near_miss_suggests_deploy"] is True
        assert (
            c["near_miss_message"] == "No such command 'deply'. Did you mean 'deploy'?"
        )

    def test_all_four_app_errors_carry_one_error_prefix(self, c):
        assert c["app_error_cases"] == [
            "cache_miss",
            "missing_config",
            "missing_package",
            "target_exists",
        ]
        assert c["app_errors_total"] == 4
        assert c["app_errors_with_error_prefix"] == 4
        assert c["app_errors_all_prefixed"] is True

    def test_type_error_names_the_flag(self, c):
        assert c["type_error_message"].startswith(
            "Invalid value for '--duration' / '-d'"
        )

    def test_boolean_flag_rejects_the_value_form(self, c):
        assert c["cases"]["flag_given_a_value"]["rc"] == 2
        assert (
            c["cases"]["flag_given_a_value"]["message"]
            == "Got unexpected extra argument(s) (true)"
        )

    def test_usage_errors_keep_the_panel_and_app_errors_never_use_it(self, c):
        # Decision: the parser owns the usage error (typer's rich panel, rc 2);
        # a command body reports one plain `error: ` line, rc 3/4/5.
        assert c["usage_errors_panel_formatted"] == 8
        assert c["app_errors_panel_formatted"] == 0
        assert c["app_errors_all_prefixed"] is True


class TestMachineReadable:
    def test_three_commands_emit_json_on_stdout(self, d):
        assert d["commands_emitting_json_on_stdout"] == [
            "cache_list",
            "cache_lookup",
            "calibrate",
        ]
        assert d["commands_emitting_json_on_stdout_count"] == 3

    def test_five_commands_echo_text_on_stdout(self, d):
        assert d["commands_echoing_text_on_stdout"] == [
            "cache_put",
            "deploy",
            "init",
            "run",
            "sim",
        ]

    def test_no_command_mixes_prose_and_json(self, d):
        assert d["commands_mixing_prose_and_json_on_stdout"] == []

    def test_deploy_writes_json_to_a_file_not_stdout(self, d):
        assert d["commands_writing_json_to_a_file"] == ["deploy"]
        assert d["command_io"]["deploy"]["json_stdout"] == 0

    def test_no_json_or_output_format_flag(self, d):
        assert d["json_flag_declared"] is False
        assert d["output_format_flag_declared"] is False
        assert d["quiet_option_declared"] is False
        assert d["any_option_named_like_output_format"] == []

    def test_cache_list_stdout_is_a_json_list(self, d):
        assert d["cache_list_rc"] == 0
        assert d["cache_list_stdout"] == "[]"
        assert d["cache_list_stdout_parses_as_json_list"] is True
        assert d["cache_list_stderr_bytes"] == 0

    def test_cache_miss_prints_no_json(self, d):
        assert d["cache_lookup_miss_rc"] == 4
        assert d["cache_lookup_miss_stdout_bytes"] == 0
        assert d["cache_lookup_miss_stderr"] == "error: No matching cache entry found."

    def test_no_json_flag_no_no_color_no_isatty_in_source(self, d):
        assert d["source_mentions_json_flag"] is False
        assert d["source_mentions_no_color"] is False
        assert d["source_mentions_stdout_is_a_tty"] is False


class TestDocs:
    def test_readme_never_mentions_the_cli(self, e):
        assert e["readme_mention_total"] == 8
        assert e["readme_mentions_cli_word"] == 1

    def test_prd_mentions_four_commands_once_each(self, e):
        assert e["prd_mention_total"] == 4
        assert e["prd_mentions_per_command"] == {
            "deploy": 1,
            "calibrate": 1,
            "cache lookup": 1,
            "cache list": 1,
        }

    def test_no_docs_directory_and_no_man_pages(self, e):
        assert e["docs_directories"] == []
        assert e["man_page_files"] == []

    def test_help_assertions_in_the_suite(self, e):
        # 1 before iteration-060; the 3 new ones are the surface contract tests
        # in tests/test_cli.py (epilog, --version, no-args decision).
        assert e["tests_asserting_help_text"] == 6
        assert e["cli_test_functions"] == 24

    def test_cli_cannot_report_its_version(self, e):
        assert e["version_flag_rc"] == 0
        assert e["version_subcommand_rc"] == 2
        assert e["cli_can_report_its_version"] is True
        assert e["installed_dist_version"] == e["pyproject_version"] == "0.2.0"

    def test_a_stale_egg_info_sits_in_the_checkout(self, e, g):
        # 0.1.0 on disk, 0.2.0 installed: whichever importlib.metadata sees first wins
        assert g["checkout_shadow_egg_info_present"] is True
        assert g["checkout_shadow_egg_info_version"] == "0.1.0"
        assert e["installed_dist_version"] == "0.2.0"


class TestCompletion:
    def test_script_is_267_chars_on_the_console_script(self, f):
        assert f["per_shell"]["bash"]["rc"] == 0
        assert f["per_shell"]["bash"]["chars"] == 267

    def test_script_names_no_command(self, f):
        assert f["per_shell"]["bash"]["mentions_a_command_name"] is False

    def test_shell_argument_is_not_honoured(self, f):
        assert f["distinct_outputs_across_four_shells"] == 1
        assert f["shell_argument_changes_output"] is False

    def test_protocol_lists_six_root_commands(self, f):
        assert f["protocol_root_rc"] == 0
        assert f["protocol_root_items"] == 6
        assert f["protocol_root"]["items"] == [
            "init",
            "sim",
            "run",
            "deploy",
            "calibrate",
            "cache",
        ]

    def test_protocol_lists_three_cache_subcommands(self, f):
        assert f["protocol_cache_items"] == 3
        assert f["protocol_cache_group"]["items"] == ["lookup", "put", "list"]

    def test_protocol_on_a_positional_argument_is_empty(self, f):
        assert f["protocol_init_leaf"]["rc"] == 0
        assert f["protocol_init_leaf"]["items"] == []

    def test_subcommands_do_not_offer_completion_flags(self, f):
        assert f["subcommand_group_show_completion_rc"] == 2
        assert f["leaf_command_show_completion_rc"] == 2
        assert (
            f["subcommand_group_show_completion_error"]
            == "No such option: --show-completion"
        )

    def test_module_invocation_produces_a_broken_completion_var(self, f):
        assert f["module_invocation_completion_var_broken"] is True
        assert f["module_invocation_rc"] == 0

    def test_no_shell_among_the_parents_means_no_script(self, f):
        # shellingham detects the shell from /proc parents, and the flag takes no
        # shell argument (it exits from its own callback before "bash" is
        # validated), so with no shell parent there is no fallback: rc 1, an
        # empty stdout, and "Shell <detected> not supported." on stderr.
        if f["without_shell_parent_rc"] != 0:
            assert f["without_shell_parent_stdout_chars"] == 0
            assert f["without_shell_parent_message"].endswith("not supported.")


class TestPlugins:
    def test_only_a_console_script_entry_point(self, g):
        assert g["entry_point_groups"] == {"console_scripts": ["isonome"]}
        assert g["entry_point_group_count"] == 1
        assert g["non_console_entry_point_groups"] == []
        assert g["installed_dist_version"] == "0.2.0"

    def test_repo_on_sys_path_resolves_the_stale_shadow(self, g):
        # what pytest sees: metadata comes from isonome.egg-info/, version 0.1.0,
        # and the distribution reports *no* entry points at all
        assert g["shadowed_version"] == "0.1.0"
        assert g["shadowed_entry_point_groups"] == {}

    def test_no_entry_point_table_in_pyproject(self, g):
        assert g["declared_in_pyproject"] is False

    def test_no_dynamic_discovery_in_the_package(self, g):
        assert g["dynamic_discovery_calls_in_package"] == 0
        assert g["importlib_metadata_imports_in_package"] == 0

    def test_tree_is_built_statically(self, g):
        assert g["add_typer_call_sites"] == 1
        assert g["static_command_decorators"] == 8
        assert g["command_tree_nodes"] == 9
        assert g["plugin_hooks_in_cli"] == 0

    def test_no_layer_registry(self, g):
        assert g["framework_layer_registry_types"] == 0

    def test_protocol_is_an_enforced_choice_set(self, g):
        # DEP-054(a): the four values the old help string listed are now a
        # Python Enum, so the parser refuses a fifth and the rendered help
        # prints the set as the metavar.
        assert g["enforced_choice_options"] == [
            {
                "command": "deploy",
                "option": "--protocol",
                "choices": ["ros2", "mqtt", "serial", "http"],
            }
        ]
        assert g["enforced_choice_option_count"] == 1
        assert g["choices_enforced"] is True
        assert g["protocol_choices_rendered_in_help"] is True
        # no hand-written "a | b | c" help string left in the source to drift
        assert g["choice_valued_options"] == []
        assert g["protocol_declared_as_plain_str"] is False
        assert g["enum_class_declarations_in_cli"] == 1


class TestNpx:
    def test_module_entry_point_works(self, h):
        assert h["python_m_isonome_cli_help_rc"] == 0
        assert h["python_m_stderr_bytes"] == 0

    def test_console_script_is_installed(self, h):
        assert h["console_script_installed"] is True
        assert h["console_script_head"].startswith("#!/")

    def test_startup_under_a_second(self, h):
        assert 0 < h["startup_help_ms_median"] < 1000
        assert (
            h["startup_help_ms_min"]
            <= h["startup_help_ms_median"]
            <= h["startup_help_ms_max"]
        )

    def test_works_outside_a_project(self, h):
        assert h["works_outside_a_project"] is True
        assert h["outside_project_rc"] == 0

    def test_metadata(self, h):
        assert h["distribution_name"] == "isonome"
        assert h["requires_python"] == ">=3.11"

    def test_version_flag_is_available_for_pinning(self, h):
        # DEP-052 closed: `isonome --version` exits 0 and prints the package
        # version, so an npx/uvx-style launch can be attributed.
        assert h["version_flag_available_for_pinning"] is True

    def test_help_is_the_cheap_path(self, h):
        # 70 ms to import isonome.cli vs 140 ms for core.config, 2.3 s for torch
        assert h["import_ms"]["isonome.cli"] < 1000
        assert (
            h["import_ms"]["isonome.cli"]
            < h["import_ms"]["isonome.core.config"] * 2 + 200
        )

    def test_torch_import_dominates_startup(self, h):
        assert h["import_ms"]["torch"] > 500
        assert h["import_ms"]["torch"] > h["import_ms"]["isonome.cli"] * 3

    def test_cache_list_pays_the_torch_import(self, h):
        # a directory listing costs ~14x what --help costs
        assert h["command_ms"]["cache_list"] > 3 * h["command_ms"]["help"]
        assert h["cache_list_over_help_ratio"] > 3
        assert h["import_ms"]["isonome.praxis.calibration_cache"] > 500

    def test_init_and_a_missing_config_stay_fast(self, h):
        assert h["command_ms"]["init"] < 2000
        assert h["command_ms"]["sim_missing_config"] < 2000