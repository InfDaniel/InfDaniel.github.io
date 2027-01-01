import I18nKey from "@i18n/i18nKey";
import { isLocale } from "@i18n/locale";
import { i18n } from "@i18n/translation";
import type { Locale } from "@/types/config";

export function pathsEqual(path1: string, path2: string) {
	const normalizedPath1 = path1.replace(/^\/|\/$/g, "").toLowerCase();
	const normalizedPath2 = path2.replace(/^\/|\/$/g, "").toLowerCase();
	return normalizedPath1 === normalizedPath2;
}

function joinUrl(...parts: string[]): string {
	const joined = parts.join("/");
	return joined.replace(/\/+/g, "/");
}

export function getLocaleHomeUrl(locale: Locale): string {
	return url(`/${locale}/`);
}

export function getLocaleAboutUrl(locale: Locale): string {
	return url(`/${locale}/about/`);
}

export function getLocaleArchiveUrl(locale: Locale): string {
	return url(`/${locale}/archive/`);
}

export function getLocaleRssUrl(locale: Locale): string {
	return url(`/${locale}/rss.xml`);
}

export function getPageUrl(page: number, locale: Locale): string {
	if (page === 1) return getLocaleHomeUrl(locale);
	return url(`/${locale}/${page}/`);
}

export function getPostUrlBySlug(slug: string, locale: Locale): string {
	return url(`/${locale}/posts/${slug}/`);
}

export function getTagUrl(tag: string, locale: Locale): string {
	if (!tag) return getLocaleArchiveUrl(locale);
	return url(`/${locale}/archive/?tag=${encodeURIComponent(tag.trim())}`);
}

export function getCategoryUrl(
	category: string | null,
	locale: Locale,
): string {
	if (
		!category ||
		category.trim() === "" ||
		category.trim().toLowerCase() ===
			i18n(I18nKey.uncategorized, locale).toLowerCase()
	)
		return url(`/${locale}/archive/?uncategorized=true`);
	return url(
		`/${locale}/archive/?category=${encodeURIComponent(category.trim())}`,
	);
}

/**
 * Builds the URL of the current page in the target locale,
 * e.g. `/en/posts/hello-world/` -> `/zh/posts/hello-world/`.
 */
export function getLocaleSwitchUrl(
	pathname: string,
	search: string,
	targetLocale: Locale,
): string {
	const base = import.meta.env.BASE_URL || "/";
	const basePrefix = base.endsWith("/") ? base.slice(0, -1) : base;
	let path = pathname;
	if (basePrefix && basePrefix !== "/" && path.startsWith(basePrefix)) {
		path = path.slice(basePrefix.length) || "/";
	}
	const segments = path.split("/").filter(Boolean);
	if (segments.length > 0 && isLocale(segments[0])) {
		segments[0] = targetLocale;
	} else {
		segments.unshift(targetLocale);
	}
	const trailing = path.endsWith("/") || segments.length === 1 ? "/" : "";
	return `${url(`/${segments.join("/")}${trailing}`)}${search}`;
}

export function getDir(path: string): string {
	const lastSlashIndex = path.lastIndexOf("/");
	if (lastSlashIndex < 0) {
		return "/";
	}
	return path.substring(0, lastSlashIndex + 1);
}

export function url(path: string) {
	return joinUrl("", import.meta.env.BASE_URL, path);
}
