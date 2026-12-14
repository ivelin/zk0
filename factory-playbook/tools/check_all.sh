#!/bin/sh
# Run the full playbook check suite, in order:
#
#   (a) rule_lint.py              — every rule file against the rule format
#   (b) brief_lint.py             — brief fixture self-test + playbook briefs
#   (c) check_links.py            — every relative markdown link resolves
#   (d) check_readme_tree.py      — the README tree map matches the tree
#   (e) check_stale_census.py     — stale-record detector fixtures
#   (f) loop_lint.py              — loop blueprints, index, and handover register
#
# Each check prints its own report; this script prints a per-check
# verdict and exits non-zero if any check fails. All paths resolve
# relative to this script's location, so a copied tree works unchanged.
set -u

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PLAYBOOK=$(dirname -- "$HERE")

status=0

run_check() {
    name=$1
    shift
    echo "=== $name ==="
    if "$@"; then
        echo "PASS: $name"
    else
        echo "FAIL: $name"
        status=1
    fi
    echo
}

run_check "rule_lint" python3 -B "$HERE/rule_lint.py"
run_check "brief_lint_self_test" python3 -B "$HERE/brief_lint.py" --self-test
run_check "brief_lint" python3 -B "$HERE/brief_lint.py" "$PLAYBOOK"
run_check "check_links" python3 -B "$HERE/check_links.py"
run_check "check_readme_tree" python3 -B "$HERE/check_readme_tree.py"
run_check "check_stale_census" python3 -B "$HERE/check_stale_census.py" --self-test
run_check "loop_lint" python3 -B "$HERE/loop_lint.py"

if [ "$status" -eq 0 ]; then
    echo "check_all: ALL CHECKS PASS"
else
    echo "check_all: FAILURES PRESENT"
fi
exit "$status"
