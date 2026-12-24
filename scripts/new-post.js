/* This script creates a new bilingual post folder with en.md and zh.md */

import fs from "fs"
import path from "path"

function getDate() {
  const today = new Date()
  const year = today.getFullYear()
  const month = String(today.getMonth() + 1).padStart(2, "0")
  const day = String(today.getDate()).padStart(2, "0")

  return `${year}-${month}-${day}`
}

const args = process.argv.slice(2)

if (args.length === 0) {
  console.error(`Error: No slug argument provided
Usage: pnpm new-post -- <slug> [title]`)
  process.exit(1)
}

const slug = args[0].replace(/^\/+|\/+$/g, "")
const title = args.slice(1).join(" ") || slug
const targetDir = path.join("./src/content/posts", slug)
const enPath = path.join(targetDir, "en.md")
const zhPath = path.join(targetDir, "zh.md")

if (fs.existsSync(enPath) || fs.existsSync(zhPath)) {
  console.error(`Error: Post "${slug}" already exists in ${targetDir}`)
  process.exit(1)
}

if (!fs.existsSync(targetDir)) {
  fs.mkdirSync(targetDir, { recursive: true })
}

const published = getDate()

const enContent = `---
title: ${JSON.stringify(title)}
published: ${published}
description: ""
image: ""
tags: []
category: ""
draft: false
lang: en
---

Write your English content here.
`

const zhContent = `---
title: ${JSON.stringify(title)}
published: ${published}
description: ""
image: ""
tags: []
category: ""
draft: false
lang: zh
---

在这里写下中文内容。
`

fs.writeFileSync(enPath, enContent)
fs.writeFileSync(zhPath, zhContent)

console.log(`Bilingual post created:`)
console.log(`  ${enPath}`)
console.log(`  ${zhPath}`)
console.log(`Edit both files to keep the English and Chinese versions in sync.`)
