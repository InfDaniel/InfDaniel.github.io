import rss from "@astrojs/rss";
import {
	getDefaultLocale,
	getHtmlLang,
	isLocale,
	LOCALES,
	resolveLocalized,
} from "@i18n/locale";
import { getSortedPosts } from "@utils/content-utils";
import { getPostUrlBySlug } from "@utils/url-utils";
import type { APIContext } from "astro";
import MarkdownIt from "markdown-it";
import sanitizeHtml from "sanitize-html";
import { siteConfig } from "@/config";

const parser = new MarkdownIt();

function stripInvalidXmlChars(str: string): string {
	return str.replace(
		// biome-ignore lint/suspicious/noControlCharactersInRegex: https://www.w3.org/TR/xml/#charsets
		/[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x9F\uFDD0-\uFDEF\uFFFE\uFFFF]/g,
		"",
	);
}

export function getStaticPaths() {
	return LOCALES.map((lang) => ({ params: { lang } }));
}

export async function GET(context: APIContext) {
	const locale = isLocale(context.params.lang)
		? context.params.lang
		: getDefaultLocale();
	const blog = await getSortedPosts(locale);

	return rss({
		title: resolveLocalized(siteConfig.title, locale),
		description:
			resolveLocalized(siteConfig.subtitle, locale) || "No description",
		site: context.site ?? "https://infdaniel.github.io/",
		items: blog.map((post) => {
			const content =
				typeof post.body === "string" ? post.body : String(post.body || "");
			const cleanedContent = stripInvalidXmlChars(content);
			return {
				title: post.data.title,
				pubDate: post.data.published,
				description: post.data.description || "",
				link: getPostUrlBySlug(post.slug, locale),
				content: sanitizeHtml(parser.render(cleanedContent), {
					allowedTags: sanitizeHtml.defaults.allowedTags.concat(["img"]),
				}),
			};
		}),
		customData: `<language>${getHtmlLang(locale)}</language>`,
	});
}
