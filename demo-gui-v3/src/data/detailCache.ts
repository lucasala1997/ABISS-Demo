/* The detail files read in this session, by URL (see detail.ts). A reload of the demo JSON forgets some of them. */

// the value is a DetailResult promise; typed loosely here so that this module needs nothing from detail.ts
export const detailCache = new Map<string, Promise<unknown>>()

/** Forgets the detail files whose URL matches. */
export function forgetDetails(match: (url: string) => boolean): void {
  for (const url of [...detailCache.keys()]) if (match(url)) detailCache.delete(url)
}
