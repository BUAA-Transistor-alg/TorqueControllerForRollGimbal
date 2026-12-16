#!/bin/bash
# =============================================================================
# 一键拉取脚本
#   拉取主仓库最新代码：允许存在未提交的改动，按 git 配置的 pull 合并方式执行；
#   仅在 git pull 失败时终止。
# 用法: ./pull.sh [选项]
#   -b, --branch <分支>  指定要拉取的分支（默认当前分支）
#   -h, --help           显示帮助
# =============================================================================
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

BRANCH=""
REMOTE_NAME="origin"

usage() {
    cat <<'EOF'
一键拉取脚本: 拉取主仓库最新代码

用法: ./pull.sh [选项]
  -b, --branch <分支>  指定要拉取的分支（默认当前分支）
  -h, --help           显示帮助

主仓库存在未提交的改动时脚本不会中止，git pull 会按 git 配置的合并方式执行；
只有当 git pull 失败（例如本地改动与远端改动冲突）时脚本才会终止。
EOF
}

log()  { echo "[pull] $*"; }
die()  { echo "[pull] 错误: $*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        -b|--branch)
            [[ $# -ge 2 ]] || die "$1 需要一个分支名"
            BRANCH="$2"
            shift 2
            ;;
        -h|--help) usage; exit 0 ;;
        *) echo "未知参数: $1"; echo; usage; exit 1 ;;
    esac
done

command -v git >/dev/null 2>&1 || die "未找到 git，请先安装 git"
git rev-parse --git-dir >/dev/null 2>&1 || die "$PROJECT_DIR 不是 git 仓库"
git remote get-url "$REMOTE_NAME" >/dev/null 2>&1 || die "找不到远端 '$REMOTE_NAME'"

if [[ -z "$BRANCH" ]]; then
    BRANCH="$(git rev-parse --abbrev-ref HEAD)"
fi
[[ "$BRANCH" != "HEAD" ]] || die "当前处于 detached HEAD，请用 -b <分支> 指定要拉取的分支"

echo "========================================"
echo "Project:  $PROJECT_DIR"
echo "Remote:   $REMOTE_NAME"
echo "Branch:   $BRANCH"
echo "========================================"

echo ""
echo "[1/2] 拉取 $REMOTE_NAME/$BRANCH ..."
git fetch "$REMOTE_NAME" --prune --tags

CURRENT_BRANCH="$(git rev-parse --abbrev-ref HEAD)"
if [[ "$CURRENT_BRANCH" != "$BRANCH" ]]; then
    git show-ref --verify --quiet "refs/heads/$BRANCH" \
        && git checkout "$BRANCH" \
        || git checkout -b "$BRANCH" --track "$REMOTE_NAME/$BRANCH"
fi

OLD_HEAD="$(git rev-parse HEAD)"
if ! git pull "$REMOTE_NAME" "$BRANCH"; then
    die "git pull 失败，请按 git 的提示处理本地未提交的改动（提交或暂存）或冲突后重试"
fi
NEW_HEAD="$(git rev-parse HEAD)"

echo ""
if [[ "$OLD_HEAD" == "$NEW_HEAD" ]]; then
    log "主仓库已是最新版本: $(git rev-parse --short HEAD)"
else
    log "主仓库更新: $(git rev-parse --short "$OLD_HEAD") -> $(git rev-parse --short "$NEW_HEAD")"
    echo "----------------------------------------"
    git --no-pager log --oneline --no-decorate "$OLD_HEAD..$NEW_HEAD"
    echo "----------------------------------------"
fi

echo ""
echo "[2/2] 当前版本: $(git rev-parse --short HEAD) $(git log -1 --pretty=%s)"
echo ""
echo "========================================"
echo "Pull succeeded!"
echo "========================================"
