# InfDaniel-Blog

Infinite Daniel 的个人双语博客，基于 [Astro](https://astro.build) 与 [Fuwari](https://github.com/saicaca/fuwari) 模板构建。

InfDaniel-Blog is Infinite Daniel's personal bilingual blog, built with [Astro](https://astro.build) and the [Fuwari](https://github.com/saicaca/fuwari) template.

## ✨ 特性 / Features

- 🌐 全站双语（中文 / English），页面右上角可手动切换语言，选择会被记住
- 📝 每篇博客同时提供 `en.md` 和 `zh.md`，正文、标题、描述、标签、分类均随语言切换
- 🔗 双语言路由：`/en/...` 与 `/zh/...`，支持 `hreflang` 与语言切换
- 🎨 亮 / 暗模式、主题色自定义、响应式布局、代码高亮
- 🔍 Pagefind 全文搜索（仅显示当前语言的结果）
- 📡 分语言 RSS：`/en/rss.xml`、`/zh/rss.xml`
- 📄 Markdown 扩展语法（数学公式、提示块、GitHub 卡片等）

## 🚀 本地开发 / Development

```sh
pnpm install
pnpm dev
pnpm build
pnpm preview
```

## ✍️ 发表双语博客 / Writing a bilingual post

使用脚本创建文章目录（同时生成英文和中文文件）：

```sh
pnpm new-post -- hello-world "Hello World"
```

生成的文件结构：

```text
src/content/posts/<slug>/
├── en.md
└── zh.md
```

`<slug>` 即文章 URL，例如 `hello-world` 对应：

- 英文：`/en/posts/hello-world/`
- 中文：`/zh/posts/hello-world/`

每个文件的 Frontmatter 示例：

```yaml
---
title: "Hello World"
published: 2026-12-23
description: "Post summary"
image: ""
tags: [Blog, Astro]
category: Blog
draft: false
lang: en # en.md 填 en，zh.md 填 zh
---
```

正文分别写在 `en.md` 与 `zh.md` 中；两种语言可以使用各自的标题、描述、标签和分类。
文章封面图片放在对应文章目录中，在 `image` 中填写文件名即可。

## ⚙️ 配置 / Configuration

- 站点信息、导航、社交链接：`src/config.ts`
- 联系邮箱：在 `src/config.ts` 的 `profileConfig.email` 中设置，会显示在侧边栏个人卡片和关于页的联系卡片中（留空则隐藏）
- 站点地址与构建配置：`astro.config.mjs`
- 关于页面：`src/content/spec/about/en.md`、`src/content/spec/about/zh.md`
- 界面翻译：`src/i18n/languages/en.ts`、`src/i18n/languages/zh_CN.ts`

默认语言通过 `src/config.ts` 中的 `siteConfig.lang` 设置（`"en"` 或 `"zh"`）。
访问 `/` 时会根据访客上次选择的语言（没有则使用默认语言）跳转到 `/en/` 或 `/zh/`。

## 📄 License

基于 [Fuwari](https://github.com/saicaca/fuwari) 模板，遵循 [MIT](LICENSE) 协议。
