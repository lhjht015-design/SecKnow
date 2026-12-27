import {
  ArrowLeft, ArrowRight, BookOpen, Check, ChevronDown, ClipboardCheck, Copy,
  FileText, Inbox, Link2, NotebookPen, RefreshCw, Search, Send, Upload, X,
} from 'lucide-react'
import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react'
import {
  notebook, type Action, type Catalog, type Config, type Draft, type Entry,
  type NotebookApi, type Page, type State,
} from './notes-api'
import './styles/notes.css'

type Tab = 'write' | 'shelf' | 'status' | 'review'
const labels: Record<State, string> = { pending: '待审核', published: '已发布', returned: '待修改' }
const emptyDraft: Draft = { title: '', topic: '', author: '', body: '' }
const tabs = [
  ['write', '写笔记', NotebookPen],
  ['shelf', '笔记库', BookOpen],
  ['status', '查进度', ClipboardCheck],
  ['review', '审核', Inbox],
] as const

function message(error: unknown) {
  return error instanceof Error ? error.message : '连接失败，请稍后再试。'
}

function NoteText({ note }: { note: Draft }) {
  return (
    <article className="reading">
      <h2>{note.title || '未命名笔记'}</h2>
      <div className="byline">{note.topic || '未分类'} · {note.author || '匿名同学'}</div>
      <div className="prose">{note.body || '写好正文后，在这里检查内容和换行。'}</div>
    </article>
  )
}

function Editor({ draft, update, topics, submit, busy, error }: {
  draft: Draft
  update: (value: Draft) => void
  topics: string[]
  submit: () => void
  busy: boolean
  error: string
}) {
  const [preview, setPreview] = useState(false)
  const [fileError, setFileError] = useState('')
  const fileInput = useRef<HTMLInputElement>(null)
  const [reading, setReading] = useState(false)
  const valid = Boolean(draft.title.trim() && draft.body.trim() && draft.topic)
  async function readFile(file: File) {
    setFileError('')
    if (!/\.(md|txt)$/i.test(file.name) || file.size > 80000) {
      setFileError('请选择 80 KB 以内的 UTF-8 格式 Markdown 或 TXT 文件。')
      return
    }
    if (draft.body.trim() && !window.confirm('用导入的文件替换当前正文？')) return
    setReading(true)
    try {
      const body = new TextDecoder('utf-8', { fatal: true }).decode(await file.arrayBuffer())
      if (!body.trim() || body.length > 20000 || body.includes('\0')) {
        throw new Error('无效内容')
      }
      update({ ...draft, title: draft.title || file.name.replace(/\.[^.]+$/, '').slice(0, 100), body })
      setPreview(false)
    } catch {
      setFileError('请检查文件的 UTF-8 编码，正文应为 1 到 20,000 字。')
    } finally {
      setReading(false)
    }
  }
  return (
    <section className="write">
      <div className="intro">
        <h1>{draft.receipt ? '修改笔记' : '分享一篇学习笔记'}</h1>
        <p>把刚弄懂的问题、课堂记录或复习心得，留给下一个遇到它的同学。</p>
      </div>
      <div className="spread">
        <form className="paper editor" onSubmit={(event) => { event.preventDefault(); if (valid) submit() }}>
          <fieldset disabled={busy || reading}>
            <div className="tools">
              <div className="switch" role="group" aria-label="编辑方式">
                <button type="button" aria-pressed={!preview} onClick={() => setPreview(false)}>编辑</button>
                <button type="button" aria-pressed={preview} onClick={() => setPreview(true)}>预览</button>
              </div>
              <input ref={fileInput} hidden type="file" accept=".md,.txt" onChange={(event) => {
                const file = event.target.files?.[0]
                event.target.value = ''
                if (file) void readFile(file)
              }} />
              <button type="button" className="link" onClick={() => fileInput.current?.click()}>
                <Upload size={15} />{reading ? '读取中' : '导入 MD / TXT'}
              </button>
            </div>
            {fileError && <p role="alert">{fileError}</p>}
            {preview ? <NoteText note={draft} /> : (
              <>
                <label className="title-field">
                  <span>笔记标题</span>
                  <input value={draft.title} maxLength={100} required placeholder="用一句话概括这篇笔记"
                    onChange={(e) => update({ ...draft, title: e.target.value })} />
                </label>
                <div className="pair">
                  <label>主题
                    <select required value={draft.topic} onChange={(e) => update({ ...draft, topic: e.target.value })}>
                      <option value="">选择学习方向</option>
                      {topics.map((topic) => <option key={topic}>{topic}</option>)}
                    </select>
                  </label>
                  <label>署名 <small>选填</small>
                    <input value={draft.author} maxLength={32} placeholder="留空则显示为匿名同学"
                      onChange={(e) => update({ ...draft, author: e.target.value })} />
                  </label>
                </div>
                <label className="body-field">
                  <span>正文</span>
                  <textarea value={draft.body} maxLength={20000} required rows={10}
                    placeholder={'先写下你想回答的问题，再用自己的话解释。\n\n可以加一个例子，最后注明参考资料。'}
                    onChange={(e) => update({ ...draft, body: e.target.value })} />
                </label>
              </>
            )}
            {error && <p role="alert">{error}</p>}
            <div className="bottom-line">
              <small>{draft.body.length.toLocaleString()} / 20,000 字</small>
              <button className="primary" type="submit" disabled={!valid}>
                <Send size={16} />{busy ? '提交中…' : draft.receipt ? '重新提交' : '提交审核'}
              </button>
            </div>
          </fieldset>
        </form>
        <aside className="margin">
          <h2><BookOpen size={18} /> 投稿前读一读</h2>
          <ol>
            <li><b>保留自己的写法</b>可以直接粘贴，也可以导入文件。正文按纯文本展示，保留换行。</li>
            <li><b>核对出处和隐私</b>只分享有权公开的内容。标明引用，删去学号、联系方式和密钥。</li>
            <li><b>保存投稿回执</b>通过审核后，班级成员可查阅正文和署名。需要修改时可用回执继续编辑。</li>
          </ol>
          {draft.receipt && <button type="button" className="link" disabled={busy || reading}
            onClick={() => { if (window.confirm('放弃本次编辑并另写一篇？')) update(emptyDraft) }}>
            <X size={15} />退出修改
          </button>}
        </aside>
      </div>
    </section>
  )
}

function Progress({ api, receipt, revise }: {
  api: NotebookApi
  receipt: string
  revise: (note: Entry, token: string) => void
}) {
  const [token, setToken] = useState(receipt)
  const [entry, setEntry] = useState<Entry | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [copied, setCopied] = useState(false)
  const receiptInput = useRef<HTMLInputElement>(null)
  async function lookup(event: FormEvent) {
    event.preventDefault()
    setBusy(true)
    setError('')
    setEntry(null)
    try { setEntry(await api.status(token.trim())) }
    catch (e) { setError(message(e)) }
    finally { setBusy(false) }
  }
  return (
    <section className="narrow">
      <h1>{receipt ? '笔记已提交' : '查询投稿进度'}</h1>
      <p>{receipt ? '请保存下方回执。关闭或刷新页面后，需要凭它再次查询和修改。' : '输入投稿时收到的回执，查看审核结果和修改意见。'}</p>
      <form className="paper lookup" onSubmit={(event) => void lookup(event)}>
        <label>投稿回执
          <input ref={receiptInput} value={token} autoComplete="off" spellCheck={false} maxLength={32} disabled={busy}
            placeholder="请输入 32 位回执" onChange={(e) => {
              setToken(e.target.value.trim()); setEntry(null); setCopied(false); setError('')
            }} />
        </label>
        <div className="bottom-line">
          <button type="button" className="link" disabled={busy || !token} onClick={async () => {
            setError('')
            try { await navigator.clipboard.writeText(token); setCopied(true) }
            catch {
              receiptInput.current?.select()
              setError('浏览器限制了自动复制。回执已选中，请手动复制。')
            }
          }}>{copied ? <Check size={15} /> : <Copy size={15} />}{copied ? '已复制' : '复制回执'}</button>
          <button type="submit" className="primary" disabled={busy || token.length !== 32}>查询进度</button>
        </div>
        {error && <p role="alert">{error}</p>}
      </form>
      {entry && <article className="paper tracking">
        <div className="row"><b>{entry.title}</b><span className="stamp">{labels[entry.status]}</span></div>
        {entry.feedback && <p className="prose">{entry.feedback}</p>}
        {entry.status === 'returned' && <button className="secondary" onClick={() => revise(entry, token)}>修改并重投</button>}
      </article>}
    </section>
  )
}

function ReviewActions({ entry, api, refresh }: {
  entry: Entry
  api: NotebookApi
  refresh: () => void
}) {
  const [feedback, setFeedback] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  async function decide(action: Action) {
    setBusy(true)
    try {
      await api.decide(entry, action, feedback.trim())
      refresh()
    } catch (e) { setError(message(e)) }
    finally { setBusy(false) }
  }
  if (entry.status === 'returned') return <p>修改意见 · {entry.feedback}</p>
  return (
    <div className="review-actions">
      <label>给投稿人的修改意见
        <textarea rows={2} value={feedback} maxLength={500} onChange={(e) => setFeedback(e.target.value)}
          placeholder="退回或撤下时必填，投稿人可凭回执查看" />
      </label>
      {error && <p role="alert">{error}</p>}
      <div className="row">
        <button className="secondary" disabled={busy || !feedback.trim()}
          onClick={() => void decide(entry.status === 'pending' ? 'return' : 'withdraw')}>
          {entry.status === 'pending' ? '退回修改' : '撤下并退回'}
        </button>
        {entry.status === 'pending' && <button className="primary" disabled={busy}
          onClick={() => void decide('publish')}><Check size={16} />通过并发布</button>}
      </div>
    </div>
  )
}

function Shelf({ api, catalog, review }: { api: NotebookApi; catalog: Catalog; review: boolean }) {
  const [section, setSection] = useState<State | 'builtin'>(review ? 'pending' : 'published')
  const [query, setQuery] = useState('')
  const [offset, setOffset] = useState(0)
  const [tick, setTick] = useState(0)
  const [page, setPage] = useState<Page | null>(null)
  const [error, setError] = useState('')
  const builtin = section === 'builtin'
  const choices = review ? ['pending', 'published', 'returned'] as const : ['published', 'builtin'] as const
  const refresh = () => { setPage(null); setTick(t => t + 1) }
  useEffect(() => {
    if (section === 'builtin') return
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      void api.page(review ? section : null, offset, query.trim(), controller.signal)
        .then(data => {
          if (controller.signal.aborted) return
          setError('')
          if (!data.items.length && offset > 0) setOffset(Math.max(0, offset - data.page_size))
          else setPage(data)
        })
        .catch(e => { if (!controller.signal.aborted) setError(message(e)) })
    }, query ? 200 : 0)
    return () => { window.clearTimeout(timer); controller.abort() }
  }, [api, review, section, offset, tick, query])
  const keywords = query.trim().toLowerCase().split(/\s+/)
  const builtins = catalog.notes.filter(note => {
    const text = [note.title, note.body, note.topic, ...note.aliases].join(' ').toLowerCase()
    return keywords.every(keyword => text.includes(keyword))
  })
  const entries = builtin ? builtins : page?.items ?? []
  const total = builtin ? entries.length : page?.total
  return (
    <section className="narrow catalog">
      <h1>{review ? '审核同学投稿' : '班级笔记库'}</h1>
      <p>{review ? '展开笔记，核对内容、出处和隐私后再发布。' : '查找同学分享的笔记，或浏览内置学习资料。'}</p>
      <div className="row">
        <div className="switch">
          {choices.map(key => <button key={key} aria-pressed={key === section} onClick={() => {
            setSection(key); setOffset(0); setPage(null); setError(''); setTick(t => t + 1)
          }}>
            {key === 'builtin' ? '内置笔记' : review ? labels[key] : '同学投稿'}
          </button>)}
        </div>
        {!builtin && <button className="link" onClick={refresh}><RefreshCw size={14} />刷新</button>}
      </div>
      {!review && <label className="find"><Search size={17} /><input type="search" aria-label="搜索笔记"
        value={query} maxLength={100} placeholder="搜索笔记，多个关键词用空格分隔"
        onChange={(e) => { setQuery(e.target.value); setPage(null); setOffset(0) }} /></label>}
      {error ? <p role="alert">{error}</p> : total === undefined ? <p>正在读取…</p> :
        total === 0 ? <p className="paper empty">{query ? '没有匹配的笔记。' : review ? '这里暂无稿件。' : '还没有同学发布笔记。可以先浏览内置笔记。'}</p> :
        <div className="paper entries">
          {entries.map((note) => (
            <details key={'id' in note ? note.id + '-' + note.revision : note.title}>
              <summary>
                <FileText size={18} />
                <span><b>{note.title}</b><small>{note.topic} · {note.author}
                  {'updated_at' in note && ' · ' + new Date(note.updated_at).toLocaleDateString()}</small></span>
                <ChevronDown size={16} />
              </summary>
              <div className="sheet">
                <div className="prose">{note.body}</div>
                {'url' in note && <a href={note.url} target="_blank" rel="noreferrer"><Link2 size={14} /> 参考原文</a>}
                {review && 'status' in note && <ReviewActions entry={note} api={api} refresh={refresh} />}
              </div>
            </details>
          ))}
        </div>}
      {!builtin && page && page.total > page.page_size && <div className="row pages">
        <button className="link" disabled={!offset} onClick={() => { setOffset(offset - page.page_size); setPage(null) }}>上一页</button>
        <small>共 {page.total} 篇</small>
        <button className="link" disabled={offset + page.page_size >= page.total}
          onClick={() => { setOffset(offset + page.page_size); setPage(null) }}>下一页</button>
      </div>}
    </section>
  )
}

export default function ClassNotes() {
  const [config, setConfig] = useState<Config | null>(null)
  const [code, setCode] = useState('')
  const api = useMemo(() => notebook(code), [code])
  const [catalog, setCatalog] = useState<Catalog | null>(null)
  const [tab, setTab] = useState<Tab>('write')
  const [draft, setDraft] = useState(emptyDraft)
  const [receipt, setReceipt] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  useEffect(() => {
    let active = true
    void notebook().config().then(async data => {
      if (!active) return
      setConfig(data)
      if (!data.requires_code) {
        const items = await notebook().catalog()
        if (active) setCatalog(items)
      }
    }).catch(e => { if (active) setError(message(e)) })
    return () => { active = false }
  }, [])
  useEffect(() => {
    if (!draft.title && !draft.body) return
    const warn = (e: BeforeUnloadEvent) => { e.preventDefault(); e.returnValue = true }
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [draft.title, draft.body])
  async function run(action: () => Promise<void>) {
    setBusy(true)
    setError('')
    try { await action() }
    catch (e) { setError(message(e)) }
    finally { setBusy(false) }
  }
  function submit() {
    void run(async () => {
      const result = await api.submit(draft)
      setReceipt(result.receipt)
      setDraft(emptyDraft)
      setTab('status')
    })
  }
  return (
    <>
      <header className="mast"><div>
        <div className="brand"><BookOpen size={21} /><strong>SecKnow</strong><span>班级笔记</span></div>
        {config?.review && <a href="/"><ArrowLeft size={15} />回到工作台</a>}
      </div></header>
      <main>
        {catalog && config ? (
          <>
            <nav aria-label="笔记功能">
              {tabs.map(([key, title, Icon]) => key === 'review' && !config.review ? null :
                <button key={key} disabled={busy} aria-current={key === tab ? 'page' : undefined}
                  onClick={() => { setTab(key); setError('') }}>
                  <Icon size={17} />{title}
                </button>)}
            </nav>
            {tab === 'write' && <Editor draft={draft} update={setDraft} submit={submit} topics={catalog.topics} error={error} busy={busy} />}
            {tab === 'status' && <Progress api={api} receipt={receipt} revise={(note, token) => {
              if ((draft.body || draft.title) && !window.confirm('用这篇稿件替换编辑中的草稿？')) return
              setDraft({ title: note.title, author: note.author, body: note.body, topic: note.topic, receipt: token })
              setTab('write')
            }} />}
            {tab === 'shelf' && <Shelf api={api} catalog={catalog} review={false} />}
            {tab === 'review' && config.review && <Shelf api={api} catalog={catalog} review />}
          </>
        ) : config?.requires_code ? (
          <form className="paper join" onSubmit={e => { e.preventDefault(); void run(async () => setCatalog(await api.catalog())) }}>
            <h1>进入班级笔记</h1>
            <p>向组织者获取本次班级码，进入后可以投稿和查阅笔记。</p>
            <label>班级码<input autoComplete="off" autoCapitalize="none" spellCheck={false}
              pattern="[ -~]{8,128}" maxLength={128} required value={code}
              disabled={busy} onChange={e => setCode(e.target.value.trim())} /></label>
            {error && <p role="alert">{error}</p>}
            <button className="primary" disabled={busy || !code}>进入 <ArrowRight size={16} /></button>
          </form>
        ) : error ? <p role="alert">{error} 请刷新重试。</p> : <p>正在打开班级笔记…</p>}
      </main>
    </>
  )
}
