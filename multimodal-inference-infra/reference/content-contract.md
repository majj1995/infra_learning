# 内容契约

每个教材章节必须先在 `chapter-manifest.json` 中登记，再按本契约撰写。`uv run --frozen python tools/check_docs.py` 会校验清单自身、章节文件、标题、Mermaid 图，以及发布区所有 Markdown 相对文件链接与 Markdown 标题锚点；CLI 成功/失败 stdout 和退出码也有回归测试。

## 验证状态

章节、命令、结果表和硬件相关结论只能使用以下三种固定状态：

| 状态 | 含义 |
| --- | --- |
| `Verified` | 已在相应环境实际运行并记录。 |
| `Syntax/Logic Checked` | 已完成语法、静态或小规模逻辑验证。 |
| `Hardware Required` | 必须在指定 GPU/NPU 环境验证；不得伪造硬件测量。 |

## 原理章节模板

原理章节必须包含下列二级标题：

```text
学习目标
为什么存在
输入
计算过程
输出
图解
源码入口
实验
常见误区
参考资料
```

## 代码流章节模板

代码流章节将原理章节中间的输入、计算和输出标题替换为：

```text
学习目标
为什么存在
调用入口
关键对象
执行时序
状态变化
输出与观测
图解
源码入口
实验
常见误区
参考资料
```

每个跨组件或跨函数代码流必须至少包含一张调用链或时序图。清单中的 `required_diagram_types` 是可接受的 Mermaid 类型集合；代码流条目必须包含 `flowchart` 或 `sequenceDiagram`，原理条目使用 `flowchart` 表示结构、计算或数据流图。

## 图示与链接

`图解`至少要有 `min_mermaid` 个 Mermaid 围栏图，且其中至少一个图的首行类型属于 `required_diagram_types`。图示必须与公式、张量形状、源码标识和适用版本一致。

`required_links` 存储相对项目根目录的真实实验或参考路径。章节必须用真正的 Markdown 相对链接指向该目标；来源表见[此处](source-registry.md)，而 `textbook/01-foundations/01-system-layers.md` 中的相对链接应写作 `[来源](../../reference/source-registry.md)`。普通文本、反引号代码和项目外 URL 不计为满足链接。清单之外的普通相对链接也必须存在；指向 Markdown 的 `#fragment` 必须匹配实际标题锚点。

## 清单字段

每个 `chapter-manifest.json` 条目必须具有：

- `path`：非空、相对项目根目录的教材 Markdown 路径。
- `required_headings`：逐字出现的非空标题数组。
- `min_mermaid`：大于零的最少 Mermaid 围栏图数。
- `required_links`：实验或参考资料的相对项目路径数组。
- `required_diagram_types`：非空的 Mermaid 图类型数组，满足其中任一种即可。
- `status`：上述三种验证状态之一。
