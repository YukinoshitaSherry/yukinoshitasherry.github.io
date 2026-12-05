---
title: Overleaf × Git × Coding Agent：多人协作论文的同步与冲突处理
date: 2026-12-05
categories:
  - 学CS/SE
tags:
  - Git&Github
  - LaTeX
  - Agent
desc: 用 Overleaf 的 Git 集成把在线论文项目克隆到本地，让 coding agent 直接在本地副本上修改并推回 Overleaf，同时合作者继续在网页上编辑。记录克隆与 token 认证的坑（403、Authentication failed、凭据缓存），Overleaf 的即时提交模型与功能限制，一次差点静默覆盖合作者修改的同步错误，以及据此定下的安全工作流、冲突处理规则、排错表和检查清单。
---

本文主要参考：

- <a href="https://docs.overleaf.com/integrations-and-add-ons/git-integration-and-github-synchronization/git">Overleaf Docs：Git integration</a>
  - 看 Known limitations 表（不支持分支、标签、LFS），以及 Git commits and the Overleaf Git integration 一节（提交如何生成、作者如何记录）
- <a href="https://docs.overleaf.com/integrations-and-add-ons/git-integration-and-github-synchronization/git/git-integration-authentication-tokens">Overleaf Docs：Git integration authentication tokens</a>
  - 看克隆 URL 格式、用户名 `git` 加 token 的认证方式、token 的有效期与数量上限
- <a href="https://git-scm.com/book/en/v2/Git-Branching-Basic-Branching-and-Merging">Pro Git：Basic Branching and Merging</a>
  - 看 Basic Merge Conflicts 一节，冲突标记的含义与手工解决流程
- <a href="https://git-scm.com/docs/git-credential">Git Docs：git-credential</a>
  - 看 `reject` 子命令，用于删除缓存中的错误凭据
- <a href="https://git-scm.com/book/en/v2/Customizing-Git-Git-Configuration">Pro Git：Git Configuration</a>
  - 看 `core.autocrlf` 一节，Windows 下换行符的转换规则

相关旧笔记：[GitHub Actions 自动化测试、发布与依赖升级 PR 实战](../2611GitHubActions自动化测试与发布)。

<br>

## 概述

### 场景

- 一篇课程论文放在 Overleaf 上，两位作者都在网页编辑器里改。
- 另一边，本地有一个 coding agent（例如 Claude Code）负责大段的修改：重写章节、核对引用、按审稿规则检查全文。
- 目标：agent 改完的版本能直接出现在 Overleaf 上，合作者在网页上的修改也能回到 agent 手里，双方的修改都不能丢。

### 三方关系

```
 合作者 A、B（浏览器）           本地（agent 工作的地方）
 ┌──────────────────┐   pull   ┌──────────────────────────┐
 │ Overleaf 在线项目 │ ───────▶ │ Git 克隆（唯一工作副本）   │
 │  网页实时编辑     │ ◀─────── │ agent 在这里改 main.tex   │
 └──────────────────┘   push   └──────────────────────────┘
          │                                │ push 之后才复制
          ▼                                ▼
     Overleaf 编译 PDF              仓库里的归档副本 / 上传包
```

- Overleaf 项目：权威版本，所有人最终看到和编译的都是它。
- Git 克隆：agent 唯一允许修改的位置。
- 归档副本：只读的镜像，只在 push 成功后从克隆复制过去，从不反向复制。

### 为什么不直接上传 zip

- 上传 zip 是整文件替换。如果合作者在你下载之后改过同一个文件，上传会把她的修改整块覆盖，Overleaf 不会提示。
- Git 按行比较修改，两个人改了不同段落时可以自动合并，改了同一段时会报冲突，而不是静默覆盖。
- Git 历史还能回答“这一段是谁、在哪次同步里改的”。

<br>

## 前置条件

### 账号与套餐

- Overleaf 云端的 Git 集成是付费功能：只有项目所有者有付费订阅（或通过学校的机构授权、早期测试资格获得该功能）时才能用。
  - 判断方法：打开 Account Settings，有 Git Integration 一节且可以生成 token，就是可用的；如果要求升级，就只能退回手动上传。
- 合作者本身不需要 Git，她们继续在网页上编辑即可。

### 认证 token

- Git authentication token：Overleaf 为 Git 访问单独签发的一串密钥，作用相当于密码，但只用于 Git。
  - 在 Account Settings → Git Integration 中点击 Generate token 生成，只显示一次，需要当场复制。
  - 有效期一年，每个账号最多 10 个。
  - 一个 token 对该账号下的所有项目都有效。
- 它不是 Overleaf 的登录密码。用登录密码去认证一定失败。
- token 应由人自己输入。agent 不应该接触这串密钥，更不应该把它写进命令行、脚本或 URL。

### 克隆 URL

- 项目网址 `https://www.overleaf.com/project/<PROJECT_ID>` 对应的 Git 地址是 `https://git.overleaf.com/<PROJECT_ID>`。
- 实际使用时建议把用户名写进 URL，即 `https://git@git.overleaf.com/<PROJECT_ID>`，这样 Git 只会询问密码（token）。
- 默认分支名是 `main`。较早克隆的仓库可能仍叫 `master`。

<br>

## 克隆与认证

### 放在哪里

- 如果论文属于一个代码仓库，可以把 Overleaf 克隆放进仓库里一个已被 `.gitignore` 忽略的目录（例如 `private/overleaf`）。
  - 好处：agent 有权限访问，同时这个嵌套仓库不会被提交到团队的代码仓库里。
  - 检查方法：`git check-ignore -v private/overleaf` 能输出匹配的忽略规则。
- 两个仓库完全独立：克隆的 remote 指向 Overleaf，外层仓库的 remote 指向 GitHub，互不影响。

### 克隆步骤

```bash
git clone https://git@git.overleaf.com/<PROJECT_ID> private/overleaf
```

- Windows 上 Git Credential Manager 会弹出登录窗口，或在终端里询问密码，此时粘贴 token。
- 认证成功后，凭据保存在 Windows 凭据管理器中，之后的 pull 和 push 不再询问。
  - 官方文档给出的是 `git config --global credential.helper store`，它把 token 以明文写进用户目录下的文件。Windows 上已有 Credential Manager 时，用后者更安全。

### 实际遇到的三次失败

| 现象 | 原因 | 处理 |
|---|---|---|
| `403`，提示 Overleaf now only supports Git authentication tokens | URL 里没有用户名，旧的用户名密码方式已停用 | 改用 `https://git@git.overleaf.com/<PROJECT_ID>` |
| `Authentication failed` | 输入的是登录密码，或凭据管理器缓存了上一次输错的值，自动重用 | 删除缓存的错误凭据后重试 |
| 不知道 token 在哪 | 从未生成过 token | Account Settings → Git Integration → Generate token |

- 删除缓存凭据只针对这个主机，不影响 GitHub 等其他站点：

```bash
printf 'protocol=https\nhost=git.overleaf.com\nusername=git\n\n' | git credential reject
```

- 一个容易误判的细节：克隆失败时终端最后一行是 `fatal: ...`，目标目录不会被创建。不要只凭“命令跑完了”就认为克隆成功，应检查目录是否存在、`git log` 是否有内容。

<br>

## Overleaf 的 Git 模型

### 提交是即时生成的

- Overleaf 自己的版本历史不是 Git。网页上的每次输入不会各自生成一个 Git 提交。
- 当有人执行 pull 或 fetch，而当前项目状态还没有对应的提交时，Overleaf 才当场生成一个。实际看到的提交信息是 `Update on Overleaf.`。
  - 因此两次 pull 之间合作者的所有修改会合并成一个提交，看不到逐次的编辑。
  - 提交的作者记为最近一次修改的人，不一定是改了大部分内容的人。
- 每次 push 也会在 Overleaf 那边生成一个更新，打开着编辑器的人会立刻看到内容变化。
- 想固定一个版本（例如提交作业前），可以在 Overleaf 的 History 里给它加 label，带 label 的版本会得到自己的提交哈希。

### 功能限制

| 功能 | 支持情况 | 对协作的影响 |
|---|---|---|
| 分支 | 不支持 | 所有人都在同一条 `main` 上工作，没有“各改各的分支再合并”的选项 |
| 标签 | 不支持 | 用 Overleaf 的 label 代替 |
| Git LFS | 不支持 | 大图、大 PDF 直接作为普通文件提交，注意项目的文件大小限制 |
| 子模块 | 项目可以作为别人的子模块，自身不能包含子模块 | 不要在 Overleaf 项目里嵌套仓库 |
| 符号链接 | 会被转成普通文件 | 下次 pull 会覆盖本地的符号链接 |
| 重命名 | 在 Overleaf 端表现为删除加新建 | 重命名文件夹并在原名处新建文件的提交会被拒绝，应拆成两次提交 |
| 修订模式与批注 | 文档不建议与 Git 混用 | push 可能导致 track changes 和 comments 丢失或错位 |

- 最后一项对多人协作最关键：如果合作者习惯用 Overleaf 的修订模式（track changes）或评论，需要事先约定，要么不用，要么在 agent 推送之前先把它们处理掉。

### 换行符

- Overleaf 存储的文本文件使用 LF 换行。Windows 上 Git 默认 `core.autocrlf=true`：检出时转成 CRLF，提交时再转回 LF。
- 检查方法：`git ls-files --eol` 中 `i/lf` 表示仓库内是 LF，`w/crlf` 表示工作区是 CRLF，这是正常状态。
- 需要警惕的情况：某个工具把整个文件写成另一种换行符并提交，diff 会显示每一行都被修改，合作者同时改动的任何一行都会变成冲突。提交前看一眼 `git diff --stat`，改动行数应与实际修改相符。

<br>

## Agent 在这套流程中的分工

### Agent 负责的部分

- `git pull` 拉取合作者的最新修改。
- 在克隆里修改 `.tex` 和 `.bib`：重写段落、补引用、统一术语、检查数字与结果文件是否一致。
- 修改后做机械检查：
  - 每个 `\cite` 的 key 都在 `.bib` 中存在。
  - 每个 `\ref` 都有对应的 `\label`。
  - 按写作规范检查的项目，例如分号数量、未定义缩写。
- 提交、再次 pull、push，并报告这次推送改了什么。

### 人负责的部分

- 生成和输入 token。agent 不接触密钥。
- 在 Overleaf 上点击 Recompile 并查看 PDF 和日志。Git 只同步源文件，不包含编译出的 PDF，agent 从克隆里看不到页数和排版效果。
- 和合作者沟通：谁在改哪一节，什么时候冻结。
- 判断冲突时两种写法保留哪一种。

### Agent 修改时的两条约束

- 只做局部替换，不整文件重写。
  - 整文件重写在 diff 里表现为几百行同时变化，Git 无法判断哪些行是合作者刚改的，后续合并几乎必然冲突，也无法审阅。
  - 局部替换让每次提交的 diff 只覆盖真正修改的段落。
- 只在克隆里改，不从别处复制文件覆盖克隆。下一节解释原因。

<br>

## 一次差点发生的静默覆盖

### 最初的做法

- 一开始，论文在仓库的另一个目录里（暂称“归档副本”）维护，agent 在那里修改。
- 同步时的步骤是：
  1. 在 Overleaf 克隆里执行 `git pull`。
  2. 把归档副本的 `main.tex` 整个复制到克隆里。
  3. `git commit` 和 `git push`。

### 问题在哪里

- 第 1 步确实把合作者在网页上的修改拉了下来，但第 2 步用一个在此之前就写好的文件把它整个覆盖了。
- 对 Git 来说，这只是“工作区里的 `main.tex` 有了新内容”，它不知道新内容是基于哪个版本改出来的，所以不会报冲突。
- 结果：合作者的修改在新提交里消失，push 正常成功，没有任何报错。只有翻 Overleaf 历史才能发现。

```
 时间线
 t0  归档副本基于版本 V0 开始修改 ──────────────┐
 t1  合作者在 Overleaf 上改了第 3 节，得到 V1      │
 t2  克隆 git pull，得到 V1                        │
 t3  cp 归档副本/main.tex → 克隆  ◀────────────────┘ 内容基于 V0
 t4  commit + push：V1 中第 3 节的修改被删除，Git 不报错
```

- 事后检查 Overleaf 历史，前两次推送之间没有合作者提交，所以没有真正丢失内容，但这个流程本身是错的。

### 根本原因

- 两个可写副本（归档副本和克隆）意味着有两份“真相”，而 Git 只能为它管理的那一份做合并。
- 文件复制绕过了 Git 的三方合并：合并需要共同祖先、我的版本、对方的版本，复制只提供了“我的版本”。
- 这与数据库里的丢失更新（lost update）是同一类问题：两个写者读取同一份数据，各自修改后写回，后写的覆盖先写的。标准解法也一样：只允许一个写入入口，并在写入时检查基线是否仍是最新的。在 Git 里，“检查基线”就是 push 之前 pull 一次并合并。

<br>

## 安全工作流

### 原则

- 克隆是唯一的工作副本，归档副本只从克隆复制，方向永远是单向的。
- 每次修改都从最新的 Overleaf 版本开始，结束时再与最新版本合并一次。
- 冲突由人判断，绝不整体采用某一方。

### 步骤

1. 开始前拉取最新版本：

```bash
cd private/overleaf
git pull
```

2. 在克隆里做局部修改（agent 用局部替换，不整文件写入）。
3. 检查改动范围，然后提交：

```bash
git diff --stat
git add main.tex
git commit -m "Revise related work: define each category, split citation lists"
```

4. 推送前再拉取一次。这期间合作者若有修改，会在这里合并：

```bash
git pull
```

5. 有冲突则按下一节处理。没有冲突就推送，不使用 `--force`：

```bash
git push
```

6. 推送成功后，把克隆里的文件复制到归档副本，用于仓库存档或生成上传包。

### 为什么 push 前还要 pull 一次

- 第 1 步到第 5 步之间可能隔了几十分钟，合作者在这段时间里的修改不在你的提交基线上。
- 如果跳过第 4 步，基线过时的 push 会被拒绝（non-fast-forward），这本身是一道保护。
- 绝不能用 `git push --force` 绕过这道保护：强制推送会把远端改成你的版本，等价于前面那次静默覆盖。

<br>

## 冲突处理

### 什么情况下会冲突

- 两边修改了同一行或相邻的几行，Git 无法判断该保留哪一边。
- 两边修改了不同段落时，`git pull` 会自动合并，不需要人工处理。
- 一方整文件重写或改了全文换行符时，几乎任何并发修改都会冲突，这正是要避免整文件重写的原因。

### 冲突长什么样

```
<<<<<<< HEAD
We propose ToolX, a tool that reads release notes ...
=======
This paper presents ToolX, which takes a repository ...
>>>>>>> origin/main
```

- `<<<<<<< HEAD` 到 `=======` 之间是本地（agent）的版本。
- `=======` 到 `>>>>>>> origin/main` 之间是 Overleaf 上合作者的版本。
- 文件中所有冲突的位置：`git diff --name-only --diff-filter=U` 列出有冲突的文件，在文件里搜索 `<<<<<<<` 找到每一处。

### 处理规则

- 逐处判断，不使用 `git checkout --ours` 或 `--theirs` 整体采用一方。
  - 合作者的修改多半是针对内容的（改数字、加限定、修事实），agent 的修改多半是针对写法的（句式、结构、术语）。通常的正确做法是在合作者的内容上重新应用 agent 的写法修改。
  - 拿不准时，把两段都发给合作者确认。
- 解决后删除所有冲突标记，再做一次机械检查（引用、标签），然后：

```bash
git add main.tex
git commit          # 使用默认的合并提交信息
git push
```

- 解决完先在 Overleaf 上编译一次，确认没有残留的 `<<<<<<<` 导致 LaTeX 报错。

### 减少冲突的约定

- 按章节分工：同一时间段内，一个人（或 agent）只改自己负责的节。
- agent 开始大改之前在群里说一声，改完 push 后再通知对方刷新页面。
- 提交前的冻结：提交截止前约定一个时间，所有人停止在网页上编辑，最后 pull 一次，生成最终版本。
- 不混用 Overleaf 的修订模式、评论和 Git 推送，或者在推送前先接受或拒绝所有修订。

<br>

## 排错

| 现象 | 可能原因 | 处理 |
|---|---|---|
| 克隆返回 `403` | URL 缺少用户名，或账号没有 Git 功能 | 使用 `https://git@git.overleaf.com/<PROJECT_ID>`，并确认 Account Settings 中有 Git Integration |
| `Authentication failed` | 用了登录密码，或缓存了错误凭据 | 用 token 作为密码，必要时 `git credential reject` 删除缓存 |
| push 被拒绝，提示 non-fast-forward 或 fetch first | Overleaf 上有新修改 | `git pull`，处理冲突后再 push，不要 `--force` |
| push 超时 | 一次提交里文件过大 | 拆小提交，或调大 `http.postBuffer` |
| diff 显示整个文件都改了 | 换行符被整体改变，或整文件重写 | 检查 `git ls-files --eol`，恢复后改用局部修改 |
| 网页上的批注、修订不见了 | Git 推送与 track changes 混用 | 推送前先处理修订和批注，事先与合作者约定 |
| 拉下来的提交作者不是实际修改的人 | Overleaf 以最近一次修改者作为作者 | 这是正常行为，具体修改看 Overleaf History |
| agent 改完后 PDF 没变 | Overleaf 未重新编译，或页面没刷新 | 刷新页面后点击 Recompile |

<br>

## 清单

### 一次性设置

- 确认项目所有者的账号有 Git 集成功能。
- 生成 token，由人自己输入，保存在系统凭据管理器中。
- 克隆到被 `.gitignore` 忽略的目录，确认外层仓库不会提交它。
- 与合作者约定：章节分工、是否使用修订模式、最终冻结时间。

### 每次同步

- 修改前 `git pull`。
- 只在克隆里做局部修改。
- `git diff --stat` 检查改动范围是否符合预期。
- 提交后再 `git pull`，逐处解决冲突。
- `git push`，不加 `--force`。
- 在 Overleaf 上重新编译，查看日志中的未定义引用和溢出警告。
- 推送成功后再更新归档副本。
