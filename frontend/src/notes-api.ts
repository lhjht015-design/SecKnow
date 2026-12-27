export interface Config {
  review: boolean
  requires_code: boolean
}

export interface Draft {
  title: string
  author: string
  topic: string
  body: string
  receipt?: string
}

export type State = 'pending' | 'published' | 'returned'
export type Action = 'publish' | 'return' | 'withdraw'

interface PublishedNote extends Draft {
  id: number
  revision: number
  updated_at: string
}

export interface Entry extends PublishedNote {
  status: State
  feedback: string
}

export interface Page {
  items: (PublishedNote | Entry)[]
  total: number
  page_size: number
}

export interface Catalog {
  topics: string[]
  notes: (Draft & { url: string; aliases: string[] })[]
}

export function notebook(code = '') {
  async function call<T>(path: string, data?: unknown, signal?: AbortSignal): Promise<T> {
    const response = await fetch('/api/notes/' + path, {
      method: data ? 'POST' : 'GET',
      cache: 'no-store',
      headers: {
        'X-SecKnow-Notes': '1',
        'X-Class-Code': code,
        ...(data ? { 'Content-Type': 'application/json' } : {}),
      },
      body: data ? JSON.stringify(data) : undefined,
      signal,
    })
    if (!response.ok) {
      const { detail } = await response.json().catch(() => ({}))
      if (typeof detail === 'string') throw new Error(detail)
      if (Array.isArray(detail) && typeof detail[0]?.msg === 'string') {
        throw new Error(detail[0].msg.replace('Value error, ', ''))
      }
      throw new Error('请求未完成，请检查网络后重试。')
    }
    return (await response.json()) as T
  }
  return {
    config: () => call<Config>('config'),
    catalog: () => call<Catalog>('catalog'),
    submit: (draft: Draft) => call<{ receipt: string }>('submit', draft),
    status: (receipt: string) => call<Entry>('status', { receipt }),
    page: (state: State | null, offset: number, query: string, signal: AbortSignal) =>
      call<Page>((state ? 'review?status=' + state : 'published?q=' + encodeURIComponent(query))
        + '&offset=' + offset, undefined, signal),
    decide: (note: Entry, action: Action, feedback: string) =>
      call<{ ok: boolean }>('review/' + note.id, { action, feedback, revision: note.revision }),
  }
}

export type NotebookApi = ReturnType<typeof notebook>
