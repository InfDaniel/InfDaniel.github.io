import { type CollectionEntry, getCollection } from "astro:content";
import I18nKey from "@i18n/i18nKey";
import { i18n } from "@i18n/translation";
import type { Locale } from "@/types/config";
import { getCategoryUrl } from "@utils/url-utils.ts";

function getFileName(id: string): string {
	return id.split(/[\\/]/).pop()?.replace(/\.md$/i, "") ?? "";
}

/**
 * Determines the locale of a post entry.
 * Posts are stored as `src/content/posts/<slug>/<locale>.md`,
 * e.g. `posts/hello-world/en.md` and `posts/hello-world/zh.md`.
 */
export function getPostLocale(entry: CollectionEntry<"posts">): Locale | null {
	const fileName = getFileName(entry.id).toLowerCase();
	if (fileName === "zh" || fileName === "zh_cn") return "zh";
	if (fileName === "en") return "en";

	const lang = (entry.data.lang ?? "").toLowerCase();
	if (lang === "zh" || lang === "zh_cn") return "zh";
	if (lang === "en") return "en";
	return null;
}

/**
 * Returns the shared slug of a post folder, stripping the locale file name.
 * `hello-world/en.md` -> `hello-world`, `tech/foo/zh.md` -> `tech/foo`.
 */
export function getPostSlug(entry: CollectionEntry<"posts">): string {
	const id = entry.id.replace(/\\/g, "/");
	const match = id.match(/^(.*?)\/(?:zh|zh_cn|en)\.md$/i);
	if (match) return match[1];
	return id.replace(/\.md$/i, "").replace(/\/index$/i, "");
}

function normalizeEntry(
	entry: CollectionEntry<"posts">,
): CollectionEntry<"posts"> {
	const slug = getPostSlug(entry);
	if (entry.slug === slug) return entry;
	return { ...entry, slug } as CollectionEntry<"posts">;
}

// Retrieve posts of a locale and sort them by publication date
async function getRawSortedPosts(locale: Locale) {
	const allBlogPosts = await getCollection("posts", ({ data }) => {
		return import.meta.env.PROD ? data.draft !== true : true;
	});

	const sorted = allBlogPosts
		.filter((entry) => getPostLocale(entry) === locale)
		.map(normalizeEntry)
		.sort((a, b) => {
			const dateA = new Date(a.data.published).getTime();
			const dateB = new Date(b.data.published).getTime();
			return dateB - dateA;
		});
	return sorted;
}

export async function getSortedPosts(locale: Locale) {
	const sorted = await getRawSortedPosts(locale);

	for (let i = 1; i < sorted.length; i++) {
		sorted[i].data.nextSlug = sorted[i - 1].slug;
		sorted[i].data.nextTitle = sorted[i - 1].data.title;
	}
	for (let i = 0; i < sorted.length - 1; i++) {
		sorted[i].data.prevSlug = sorted[i + 1].slug;
		sorted[i].data.prevTitle = sorted[i + 1].data.title;
	}

	return sorted;
}

export type PostForList = {
	slug: string;
	data: CollectionEntry<"posts">["data"];
};

export async function getSortedPostsList(
	locale: Locale,
): Promise<PostForList[]> {
	const sortedFullPosts = await getRawSortedPosts(locale);

	// delete post.body
	const sortedPostsList = sortedFullPosts.map((post) => ({
		slug: post.slug,
		data: post.data,
	}));

	return sortedPostsList;
}

export type Tag = {
	name: string;
	count: number;
};

export async function getTagList(locale: Locale): Promise<Tag[]> {
	const allBlogPosts = await getCollection<"posts">("posts", ({ data }) => {
		return import.meta.env.PROD ? data.draft !== true : true;
	});

	const countMap: { [key: string]: number } = {};
	allBlogPosts
		.filter((post) => getPostLocale(post) === locale)
		.forEach((post: { data: { tags: string[] } }) => {
			post.data.tags.forEach((tag: string) => {
				if (!countMap[tag]) countMap[tag] = 0;
				countMap[tag]++;
			});
		});

	// sort tags
	const keys: string[] = Object.keys(countMap).sort((a, b) => {
		return a.toLowerCase().localeCompare(b.toLowerCase());
	});

	return keys.map((key) => ({ name: key, count: countMap[key] }));
}

export type Category = {
	name: string;
	count: number;
	url: string;
};

export async function getCategoryList(locale: Locale): Promise<Category[]> {
	const allBlogPosts = await getCollection<"posts">("posts", ({ data }) => {
		return import.meta.env.PROD ? data.draft !== true : true;
	});
	const count: { [key: string]: number } = {};
	allBlogPosts
		.filter((post) => getPostLocale(post) === locale)
		.forEach((post: { data: { category: string | null } }) => {
			if (!post.data.category) {
				const ucKey = i18n(I18nKey.uncategorized, locale);
				count[ucKey] = count[ucKey] ? count[ucKey] + 1 : 1;
				return;
			}

			const categoryName =
				typeof post.data.category === "string"
					? post.data.category.trim()
					: String(post.data.category).trim();

			count[categoryName] = count[categoryName] ? count[categoryName] + 1 : 1;
		});

	const lst = Object.keys(count).sort((a, b) => {
		return a.toLowerCase().localeCompare(b.toLowerCase());
	});

	const ret: Category[] = [];
	for (const c of lst) {
		ret.push({
			name: c,
			count: count[c],
			url: getCategoryUrl(c, locale),
		});
	}
	return ret;
}
