import {
  ArrowRight,
  BookOpen,
  Check,
  ChevronRight,
  CircleAlert,
  CircleCheck,
  Copy,
  Cpu,
  Database,
  FileSearch,
  Gauge,
  GitFork,
  Layers3,
  Link2,
  LoaderCircle,
  LockKeyhole,
  Network,
  Search,
  Settings2,
  ShieldCheck,
  Sparkles,
  TerminalSquare,
  Upload,
  X,
} from 'lucide-react'
import { type FormEvent, type ReactNode, useEffect, useEffectEvent, useMemo, useRef, useState } from 'react'
import {
  enqueueIndex,
  fetchChunk,
  fetchChunkGraph,
  fetchDocumentPageAudit,
  fetchDocuments,
  fetchJob,
  fetchRuntimeConfig,
  fetchSources,
  fetchStudyCatalog,
  searchKnowledge,
  uploadDocuments,
} from './api'
import ModelSetup from './components/ModelSetup'
import type { SearchResult as SearchResponse } from './api'
import './styles/workspace.css'
import { ChainView } from './components/ChainView'
import type {
  Citation,
  DocumentPageAudit,
  DocumentSummary,
  EvidenceItem,
  GovernedSource,
  GraphResponse,
  IndexJob,
  RuntimeMode,
  SearchHit,
  ViewId,
} from './types'

const MODE_DETAILS: Record<
  RuntimeMode,
  { label: string; compact: string; description: string; icon: typeof Search }
> = {
  'strict-lexical': {
    label: '严格词法',
    compact: 'Lexical',
    description: 'SQLite FTS5 + TF-IDF；不加载 Torch、向量模型或生成模型。',
    icon: FileSearch,
  },
  competition: {
    label: '混合检索',
    compact: 'Hybrid',
    description: '本机 BGE-M3 可用时加入语义检索，缺少模型时使用词法检索。',
    icon: ShieldCheck,
  },
  enhanced: {
    label: '增强检索',
    compact: 'Enhanced',
    description: '混合召回与可选重排。',
    icon: Network,
  },
  llm: {
    label: 'LLM 辅助',
    compact: 'Local LLM',
    description: '在增强检索后请求显式配置的本地 LLM；无云端回退。',
    icon: Sparkles,
  },
}

const MODE_CAPABILITY: Record<RuntimeMode, number> = {
  'strict-lexical': 0,
  competition: 1,
  enhanced: 2,
  llm: 3,
}

const NAV_ITEMS: { id: ViewId; label: string; icon: typeof Search }[] = [
  { id: 'search', label: '知识检索', icon: Search },
  { id: 'chain', label: '验证链', icon: ShieldCheck },
  { id: 'sources', label: '知识源', icon: Database },
  { id: 'settings', label: '运行设置', icon: Settings2 },
]

const EXAMPLE_QUERIES = [
  '进程和线程有什么区别？',
  '为什么浏览器会发送预检请求？',
  '《程序员的自我修养》动态链接',
]

function formatLocation(citation: Citation): string {
  const parts: string[] = []
  if (citation.page_start) {
    parts.push(
      citation.page_end && citation.page_end !== citation.page_start
        ? `第 ${citation.page_start}–${citation.page_end} 页`
        : `第 ${citation.page_start} 页`,
    )
  }
  if (citation.line_start) {
    parts.push(
      citation.line_end && citation.line_end !== citation.line_start
        ? `行 ${citation.line_start}–${citation.line_end}`
        : `行 ${citation.line_start}`,
    )
  }
  if (citation.section_path?.length) parts.push(citation.section_path.join(' / '))
  return parts.join(' · ') || citation.relative_path || '文档位置未标注'
}

function pagePreviewUrl(citation: Citation): string | null {
  if (!citation.relative_path?.toLocaleLowerCase().endsWith('.pdf') || !citation.page_start) {
    return null
  }
  const encodedPath = citation.relative_path
    .replaceAll('\\', '/')
    .split('/')
    .map(encodeURIComponent)
    .join('/')
  return `/api/pages/${encodedPath}?page=${citation.page_start}&dpi=144`
}

function pageAuditPreviewUrl(relativePath: string, page: number): string | null {
  if (!relativePath.toLocaleLowerCase().endsWith('.pdf')) return null
  const encodedPath = relativePath
    .replaceAll('\\', '/')
    .split('/')
    .map(encodeURIComponent)
    .join('/')
  return `/api/pages/${encodedPath}?page=${page}&dpi=144`
}

function formatScore(score: number): string {
  if (!Number.isFinite(score)) return '—'
  if (score > 0 && score < 0.01) return score.toFixed(4)
  return score.toFixed(3)
}

function App() {
  const [incoming, setIncoming] = useState<File[] | null>(null)
  const [dragging, setDragging] = useState(false)
  const [view, setView] = useState<ViewId>('search')
  const [query, setQuery] = useState('')
  const [mode, setMode] = useState<RuntimeMode>('strict-lexical')
  const [serverMode, setServerMode] = useState<RuntimeMode>('strict-lexical')
  const [generativeAvailable, setGenerativeAvailable] = useState(false)
  const [capabilities, setCapabilities] = useState<Record<string, boolean>>({})
  const [llmEnabled, setLlmEnabled] = useState(false)
  const [topK, setTopK] = useState(12)
  const [response, setResponse] = useState<SearchResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [lastQuery, setLastQuery] = useState('')
  const controllerRef = useRef<AbortController | null>(null)

  useEffect(() => () => controllerRef.current?.abort(), [])

  useEffect(() => {
    const controller = new AbortController()
    void fetchRuntimeConfig(controller.signal)
      .then((config) => {
        setServerMode(config.mode)
        setMode(config.mode === 'llm' ? 'enhanced' : 'strict-lexical')
        setGenerativeAvailable(config.generative_enabled)
        setCapabilities(config.capabilities)
        if (!config.generative_enabled) setLlmEnabled(false)
      })
      .catch(() => {
        setServerMode('strict-lexical')
        setMode('strict-lexical')
        setGenerativeAvailable(false)
        setLlmEnabled(false)
      })
    return () => controller.abort()
  }, [])

  const runSearch = async (event?: FormEvent, suggestedQuery?: string) => {
    event?.preventDefault()
    const nextQuery = (suggestedQuery ?? query).trim()
    if (!nextQuery || loading) return
    if (suggestedQuery) setQuery(suggestedQuery)
    setLastQuery(nextQuery)
    setLoading(true)
    setError(null)
    controllerRef.current?.abort()
    const controller = new AbortController()
    controllerRef.current = controller
    try {
      const result = await searchKnowledge(
        { query: nextQuery, mode, top_k: topK, use_llm: llmEnabled },
        controller.signal,
      )
      setResponse(result)
    } catch (reason) {
      if (reason instanceof DOMException && reason.name === 'AbortError') return
      setResponse(null)
      setError(reason instanceof Error ? reason.message : '检索请求失败，请稍后重试。')
    } finally {
      if (controllerRef.current === controller) setLoading(false)
    }
  }

  const switchMode = (nextMode: RuntimeMode) => {
    if (MODE_CAPABILITY[nextMode] > MODE_CAPABILITY[serverMode]) return
    setMode(nextMode)
    if (nextMode === 'strict-lexical') setLlmEnabled(false)
  }

  return (
    <div className="app-shell"
      onDragOver={e => {
        if (!Array.from(e.dataTransfer.types).includes('Files')) return
        e.preventDefault()
        e.dataTransfer.dropEffect = 'copy'
        setDragging(true)
      }}
      onDragLeave={e => { if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragging(false) }}
      onDrop={e => {
        setDragging(false)
        const files = Array.from(e.dataTransfer.files)
        if (!files.length) return
        e.preventDefault()
        setIncoming(files)
        setView('sources')
      }}>
      {dragging && <div className="drop-cover"><div><Upload size={30} />松开即可导入本地知识库</div></div>}
      <a className="skip-link" href="#main-content">
        跳到主要内容
      </a>
      <aside className="sidebar" aria-label="主导航">
        <button className="brand" type="button" onClick={() => setView('search')}>
          <span className="brand-mark" aria-hidden="true">
            <ShieldCheck size={22} strokeWidth={2.2} />
          </span>
          <span>
            <strong>SecKnow</strong>
            <small>SECURITY INTELLIGENCE</small>
          </span>
        </button>

        <nav className="nav-list" aria-label="功能">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon
            return (
              <button
                key={item.id}
                type="button"
                className={view === item.id ? 'nav-item active' : 'nav-item'}
                aria-current={view === item.id ? 'page' : undefined}
                onClick={() => setView(item.id)}
              >
                <Icon size={18} />
                <span>{item.label}</span>
                {view === item.id && <ChevronRight className="nav-arrow" size={16} />}
              </button>
            )
          })}
        </nav>

        <div className="sidebar-spacer" />
        <div className="privacy-card">
          <div className="privacy-icon" aria-hidden="true">
            <LockKeyhole size={17} />
          </div>
          <div>
            <strong>离线优先</strong>
            <p>搜索内容仅发送至本机 API，不包含任何云端回退。</p>
          </div>
        </div>
        <div className="sidebar-footer">
          <span className="status-dot" />
          <span>本地工作台</span>
          <span className="version">v0.1</span>
        </div>
      </aside>

      <div className="workspace">
        <header className="topbar">
          <div className="breadcrumb">
            <span>工作台</span>
            <ChevronRight size={14} />
            <strong>{NAV_ITEMS.find((item) => item.id === view)?.label}</strong>
          </div>
          <div className="topbar-actions">
            <div className="mode-pill" title={MODE_DETAILS[mode].description}>
              <span className={llmEnabled ? 'mode-dot llm' : 'mode-dot'} />
              {MODE_DETAILS[mode].label}
            </div>
            <button
              className={llmEnabled ? 'model-button enabled' : 'model-button'}
              type="button"
              aria-pressed={llmEnabled}
              onClick={() => {
                if (!generativeAvailable) { setView('settings'); return }
                if (!llmEnabled && mode === 'strict-lexical') switchMode('competition')
                setLlmEnabled(!llmEnabled)
              }}
            >
              <Cpu size={16} />
              {llmEnabled ? 'LLM 推理' : generativeAvailable ? '自研推理' : '配置模型'}
            </button>
          </div>
        </header>

        <main id="main-content" tabIndex={-1}>
          {view === 'search' && (
            <SearchView
              query={query}
              setQuery={setQuery}
              onClear={() => {
                setQuery('')
                setResponse(null)
                setError(null)
              }}
              mode={mode}
              setMode={switchMode}
              serverMode={serverMode}
              generativeAvailable={generativeAvailable}
              llmEnabled={llmEnabled}
              setLlmEnabled={setLlmEnabled}
              loading={loading}
              error={error}
              response={response}
              lastQuery={lastQuery}
              onSearch={runSearch}
            />
          )}
          {view === 'chain' && <ChainView />}
          {view === 'sources' && <SourcesView incoming={incoming} consumed={() => setIncoming(null)} onSearch={() => setView('search')} />}
          {view === 'settings' && (
            <SettingsView
              mode={mode}
              setMode={switchMode}
              serverMode={serverMode}
              onReady={active => {
                setGenerativeAvailable(active)
                if (!active) setLlmEnabled(false)
              }}
              topK={topK}
              setTopK={setTopK}
              capabilities={capabilities}
            />
          )}
        </main>
      </div>
    </div>
  )
}

interface SearchViewProps {
  query: string
  setQuery: (value: string) => void
  onClear: () => void
  mode: RuntimeMode
  setMode: (value: RuntimeMode) => void
  serverMode: RuntimeMode
  generativeAvailable: boolean
  llmEnabled: boolean
  setLlmEnabled: (value: boolean) => void
  loading: boolean
  error: string | null
  response: SearchResponse | null
  lastQuery: string
  onSearch: (event?: FormEvent, suggestedQuery?: string) => Promise<void>
}

function SearchView({
  query,
  setQuery,
  onClear,
  mode,
  setMode,
  serverMode,
  generativeAvailable,
  llmEnabled,
  setLlmEnabled,
  loading,
  error,
  response,
  lastQuery,
  onSearch,
}: SearchViewProps) {
  const hasResults = Boolean(response || error || loading)
  const [catalog, setCatalog] = useState<Record<string, string[]>>({})
  const [selected, setSelected] = useState('')
  useEffect(() => {
    const controller = new AbortController()
    void fetchStudyCatalog(controller.signal).then(setCatalog).catch(() => {
      // Search also works with older local servers that have no notes endpoint.
    })
    return () => controller.abort()
  }, [])
  const groups = Object.keys(catalog)
  const current = selected || groups[0] || ''
  const titles = catalog[current] || []
  return (
    <div className={hasResults ? 'search-page results-state' : 'search-page'}>
      <section className="search-hero" aria-labelledby="search-title">
        <div className="eyebrow">
          <span /> OFFLINE SECURITY KNOWLEDGE
        </div>
        <h1 id="search-title">
          查概念，<em>读原文。</em>
        </h1>
        <p>
          粘贴题目查考点，或用《书名》限定资料。也可直接把文件拖到窗口中。
        </p>

        <form className="search-form" onSubmit={(event) => void onSearch(event)}>
          <label className="sr-only" htmlFor="knowledge-query">
            搜索知识库
          </label>
          <div className="search-box">
            <Search className="search-leading" size={22} aria-hidden="true" />
            <textarea
              id="knowledge-query"
              rows={1}
              maxLength={4000}
              onKeyDown={event => {
                if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                  event.preventDefault()
                  event.currentTarget.form?.requestSubmit()
                }
              }}
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="输入关键词或粘贴题干，Shift + Enter 换行…"
              autoComplete="off"
              spellCheck={false}
              disabled={loading}
            />
            {query && !loading && (
              <button
                className="clear-button"
                type="button"
                aria-label="清空搜索内容"
                onClick={onClear}
              >
                <X size={17} />
              </button>
            )}
            <button className="search-submit" type="submit" disabled={!query.trim() || loading}>
              {loading ? <LoaderCircle className="spin" size={18} /> : <ArrowRight size={18} />}
              <span>{loading ? '检索中' : '开始检索'}</span>
            </button>
          </div>

          <div className="search-options">
            <label>
              <span>检索模式</span>
              <select
                value={mode}
                onChange={(event) => setMode(event.target.value as RuntimeMode)}
                disabled={loading}
              >
                {(Object.keys(MODE_DETAILS) as RuntimeMode[]).filter(value => value !== 'llm').map((value) => (
                  <option
                    value={value}
                    key={value}
                    disabled={MODE_CAPABILITY[value] > MODE_CAPABILITY[serverMode]}
                  >
                    {MODE_DETAILS[value].label}
                  </option>
                ))}
              </select>
            </label>
            <span className="option-divider" />
            <label>
              <span>推理方式</span>
              <select value={llmEnabled ? 'llm' : 'local'} disabled={loading} onChange={e => {
                const llm = e.target.value === 'llm'
                if (llm && mode === 'strict-lexical') setMode('competition')
                setLlmEnabled(llm)
              }}>
                <option value="local">自研推理</option>
                <option value="llm" disabled={!generativeAvailable}>LLM 推理{generativeAvailable ? '' : '（待配置）'}</option>
              </select>
            </label>
            <span className="safe-label"><LockKeyhole size={13} /> 本机处理</span>
          </div>
        </form>

        {!hasResults && (
          <div className="suggestions" aria-label="示例问题">
            <span>试试搜索</span>
            <div>
              {EXAMPLE_QUERIES.map((example) => (
                <button key={example} type="button" onClick={() => void onSearch(undefined, example)}>
                  {example}
                  <ArrowRight size={13} />
                </button>
              ))}
            </div>
          </div>
        )}
      </section>

      {!hasResults && groups.length > 0 && (
        <section className="study-shelf" aria-labelledby="study-title">
          <header>
            <h2 id="study-title"><BookOpen size={18} /> 学习笔记</h2>
            <span>{groups.length} 个主题 · {Object.values(catalog).flat().length} 篇</span>
          </header>
          <div className="study-nav" role="group" aria-label="选择笔记主题">
            {groups.map((group) => (
              <button key={group} type="button" aria-pressed={group === current}
                onClick={() => setSelected(group)}>{group}</button>
            ))}
          </div>
          <div className="study-list" aria-live="polite">
            {titles.map((title, index) => (
              <button type="button" key={title} onClick={() => void onSearch(undefined, '笔记：' + title)}>
                <span>{String(index + 1).padStart(2, '0')}</span>
                {title}<ChevronRight size={15} aria-hidden="true" />
              </button>
            ))}
          </div>
        </section>
      )}
      {hasResults && !loading && (
        <button className="study-return" type="button" onClick={onClear}>
          <BookOpen size={14} /> 返回查询
        </button>
      )}
      {loading && <SearchProgress query={lastQuery} mode={mode} />}
      {error && <ErrorState message={error} onRetry={() => void onSearch()} />}
      {response && !loading && <Results response={response} />}
    </div>
  )
}

function SearchProgress({ query, mode }: { query: string; mode: RuntimeMode }) {
  return (
    <section className="progress-card" aria-live="polite" aria-busy="true">
      <div className="progress-spinner"><LoaderCircle className="spin" size={26} /></div>
      <div className="progress-copy">
        <strong>正在检索“{query}”</strong>
        <span>{MODE_DETAILS[mode].description}</span>
        <div className="progress-line"><span /></div>
      </div>
      <div className="progress-steps" aria-hidden="true">
        <span className="done"><Check size={12} /> 查询分析</span>
        <span className="active"><span className="pulse-dot" /> 多路召回</span>
        <span>证据重组</span>
      </div>
    </section>
  )
}

function ErrorState({ message, onRetry }: { message: string; onRetry: () => void }) {
  return (
    <section className="error-card" role="alert">
      <span><CircleAlert size={22} /></span>
      <div>
        <strong>无法完成检索</strong>
        <p>{message}</p>
      </div>
      <button type="button" onClick={onRetry}>重新尝试</button>
    </section>
  )
}

function Results({ response }: { response: SearchResponse }) {
  const [copied, setCopied] = useState<string | null>(null)
  const [tableView, setTableView] = useState<'both' | 'image' | 'text'>('both')
  const evidenceItems = response.answer?.sections.flatMap((section) => section.items) ?? []
  const hits = response.hits.length
    ? response.hits
    : evidenceItems.map((item, index) => evidenceToHit(item, index))
  const generatedText = response.generated_answer

  const copyText = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text)
      setCopied(id)
      window.setTimeout(() => setCopied(null), 1600)
    } catch {
      setCopied(null)
    }
  }

  return (
    <section className="results" aria-labelledby="results-title">
      <div className="results-summary">
        <div>
          <span className="result-kicker">RETRIEVAL COMPLETE</span>
          <h2 id="results-title">检索证据</h2>
          <p>{response.answer?.summary || `找到 ${hits.length} 条可追溯证据。`}</p>
        </div>
        <dl>
          <div><dt>证据</dt><dd>{hits.length}</dd></div>
          <div><dt>耗时</dt><dd>{Math.round(response.elapsed_ms)} ms</dd></div>
          <div>
            <dt>模式</dt>
            <dd>{MODE_DETAILS[response.mode as RuntimeMode]?.compact ?? response.mode}</dd>
          </div>
        </dl>
      </div>

      {response.reasoning && <article className="inference">
        <h3><Network size={17} />{response.reasoning.topics.length ? '可能考点' : '检索线索'}</h3>
        <div className="clue-list">
          {(response.reasoning.topics.length ? response.reasoning.topics : response.reasoning.terms).map(t => <span key={t}>{t}</span>)}
        </div>
        {response.reasoning.calculation && <p><b>计算过程 </b>{response.reasoning.calculation}</p>}
        {response.reasoning.links.map(link => <small key={link}>{link}</small>)}
      </article>}
      <div className="table-view-control" role="group" aria-label="表格显示方式">
        <span>表格显示</span>
        {([
          ['both', '图文'],
          ['image', '图片'],
          ['text', '文本'],
        ] as const).map(([mode, label]) => (
          <button
            key={mode}
            type="button"
            className={tableView === mode ? 'active' : ''}
            onClick={() => setTableView(mode)}
          >
            {label}
          </button>
        ))}
      </div>

      {response.warnings.length > 0 && (
        <div className="warning-stack" role="status">
          {Array.from(new Set(response.warnings)).map((warning) => (
            <div key={warning}><CircleAlert size={16} /><span>{warning}</span></div>
          ))}
        </div>
      )}

      {generatedText && (
        <article className="generated-card">
          <div className="generated-heading">
            <span><Sparkles size={16} /> 本地 LLM 推理</span>
            <small>证据编号按下方来源列出</small>
          </div>
          <p>{generatedText}</p>
          <div className="answer-citations">
            {evidenceItems.slice(0, 5).map((item,i) => (
              <span key={item.evidence_id}>[E{i+1}] {item.citation.title} · {formatLocation(item.citation)}</span>
            ))}
          </div>
        </article>
      )}

      {hits.length ? (
        <div className="evidence-layout">
          <div className="evidence-list">
            {hits.map((hit) => (
              <EvidenceCard
                key={hit.chunk.chunk_id}
                hit={hit}
                copied={copied === hit.chunk.chunk_id}
                onCopy={() => void copyText(hit.chunk.chunk_id, [
                  hit.chunk.text,
                  '',
                  hit.chunk.citation.title + ' · ' + formatLocation(hit.chunk.citation),
                  hit.chunk.citation.url ?? hit.chunk.citation.relative_path ?? '',
                ].join('\n').trim())}
                query={response.query}
                tableView={tableView}
              />
            ))}
          </div>
          <aside className="result-aside" aria-label="结果说明">
            <div className="aside-card">
              <div className="aside-title"><Gauge size={16} /> 排名说明</div>
              <p>
                {response.ranking_score_calibrated
                  ? '当前分数已经过校准，可作为相关度参考。'
                  : '当前分数用于结果排序，未经概率校准，不代表事实置信度。'}
              </p>
            </div>
            <div className="aside-card">
              <div className="aside-title"><ShieldCheck size={16} /> 证据原则</div>
              <ul>
                <li>优先核对原文与版本</li>
                <li>交叉验证多个独立来源</li>
                <li>语料内容不会被执行</li>
              </ul>
            </div>
          </aside>
        </div>
      ) : (
        <div className="empty-results">
          <FileSearch size={28} />
          <strong>未找到匹配证据</strong>
          <p>试试更短的关键词，或去掉书名号查找其他资料。</p>
        </div>
      )}
    </section>
  )
}

function evidenceToHit(item: EvidenceItem, index: number): SearchHit {
  return {
    chunk: {
      chunk_id: item.evidence_id,
      source_id: item.citation.source_id,
      source_version: item.citation.source_version,
      text: item.text,
      citation: item.citation,
    },
    score: item.score,
    rank: index + 1,
    channels: item.channels ?? {},
    graph_paths: item.graph_paths ?? [],
    explanation: item.explanation,
  }
}

const CODE_HINT =
  /^\s|\{|\}|;\s*$|\b0x[0-9a-f]+\b|\btext:|\b(?:mov|call|push|pop|ret|retn|jmp|leave|lea|add|sub|xor|cmp|test|fgets|printf|puts|read|write|malloc|free|eax|ebx|ecx|edx|esi|edi|ebp|esp|dword|qword)\b/i

const CJK_HINT = /[一-鿿]/
const FENCE_HINT = /^```/
const HEADING_HINT = /^\s*#{1,6}\s+/
const TABLE_HINT = /^\s*\|.*\|\s*$/
// 超长的无中文数据行（二进制 / hex / base64 / URL 编码）按代码渲染，
// 否则切出来的 3–4 KB 片段会变成一整段普通文字。
const DATA_LINE = /^[^一-鿿]{200,}$/

type EvidenceBlock =
  | { kind: 'prose'; text: string }
  | { kind: 'code'; text: string }
  | { kind: 'heading'; text: string }
  | { kind: 'quote'; text: string }
  | { kind: 'list'; text: string; ordered: boolean }
  | { kind: 'hr' }
  | { kind: 'image'; alt: string; url: string }
  | { kind: 'table'; rows: string[][] }

const IMAGE_LINE = /^\s*!\[([^\]]*)\]\(([^)]+)\)\s*$/
const HR_LINE = /^\s*(?:-{3,}|\*{3,}|_{3,})\s*$/
const QUOTE_LINE = /^\s*>\s?(.*)$/
const LIST_ITEM = /^\s*(?:(\d+)[.)]|[-*+])\s+(.+)$/

function splitEvidence(text: string): EvidenceBlock[] {
  const lines = text.replace(/\r\n/g, '\n').split('\n')
  const blocks: EvidenceBlock[] = []
  let prose = ''
  let code: string[] = []
  let inCode = false
  let inFence = false
  let fence: string[] = []
  let tableRows: string[][] = []
  const flushProse = () => {
    const value = prose.trim()
    if (value) blocks.push({ kind: 'prose', text: value })
    prose = ''
  }
  const flushCode = () => {
    if (code.length) blocks.push({ kind: 'code', text: code.join('\n') })
    code = []
    inCode = false
  }
  const flushTable = () => {
    if (tableRows.length) blocks.push({ kind: 'table', rows: tableRows })
    tableRows = []
  }
  for (const raw of lines) {
    const line = raw.trimEnd()
    if (FENCE_HINT.test(line.trim())) {
      if (inFence) {
        if (fence.length) blocks.push({ kind: 'code', text: fence.join('\n') })
        fence = []
        inFence = false
      } else {
        flushProse()
        flushCode()
        inFence = true
      }
      continue
    }
    if (inFence) {
      fence.push(raw)
      continue
    }
    if (!TABLE_HINT.test(line) && tableRows.length) flushTable()
    if (!line.trim()) {
      if (!inCode) flushProse()
      else code.push('')
      continue
    }
    const image = IMAGE_LINE.exec(line)
    if (image) {
      flushProse()
      flushCode()
      blocks.push({ kind: 'image', alt: image[1] ?? '', url: image[2] ?? '' })
      continue
    }
    if (HR_LINE.test(line)) {
      flushProse()
      flushCode()
      blocks.push({ kind: 'hr' })
      continue
    }
    const quote = QUOTE_LINE.exec(line)
    if (quote) {
      flushProse()
      flushCode()
      const last = blocks[blocks.length - 1]
      if (last && last.kind === 'quote') last.text += `\n${quote[1] ?? ''}`
      else blocks.push({ kind: 'quote', text: quote[1] ?? '' })
      continue
    }
    const item = LIST_ITEM.exec(line)
    if (item) {
      flushProse()
      flushCode()
      const ordered = item[1] !== undefined
      const last = blocks[blocks.length - 1]
      if (last && last.kind === 'list' && last.ordered === ordered) {
        last.text += `\n${(item[2] ?? '').trim()}`
      } else {
        blocks.push({ kind: 'list', text: (item[2] ?? '').trim(), ordered })
      }
      continue
    }
    if (HEADING_HINT.test(line)) {
      flushProse()
      flushCode()
      blocks.push({ kind: 'heading', text: line.replace(HEADING_HINT, '') })
      continue
    }
    if (TABLE_HINT.test(line)) {
      // 管道表按真正的表格渲染，合并表头在入库时已展开成重复组标题
      if (/^\s*\|[\s:|-]+\|\s*$/.test(line)) continue
      flushProse()
      flushCode()
      const cells = line
        .trim()
        .replace(/^\|/, '')
        .replace(/\|$/, '')
        .split('|')
        .map((cell) => cell.trim())
      tableRows.push(cells)
      continue
    }
    const explicitCode = CODE_HINT.test(line) || DATA_LINE.test(line)
    // 已经在代码块里时，短的、不含中文的行视为续行（汇编写法千奇百怪）
    const continuation = inCode && !CJK_HINT.test(line) && line.trim().length <= 48
    if (explicitCode || continuation) {
      flushProse()
      code.push(raw)
      inCode = true
    } else {
      flushCode()
      prose = prose ? `${prose} ${line.trim()}` : line.trim()
    }
  }
  if (inFence && fence.length) blocks.push({ kind: 'code', text: fence.join('\n') })
  flushTable()
  flushProse()
  flushCode()
  return blocks
}

function queryTerms(query: string): string[] {
  const terms = query
    .split(/[\s，。、；：？！?,;:!()（）[\]【】]+/)
    .map((term) => term.trim())
    .filter((term) => term.length >= 2)
  return Array.from(new Set(terms)).slice(0, 6)
}

function highlightTerms(text: string, terms: string[]): ReactNode {
  const usable = terms.filter((term) => term.length >= 2)
  if (!usable.length) return text
  const escaped = usable.map((term) => term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
  const matcher = new RegExp(`(${escaped.join('|')})`, 'gi')
  const lowered = new Set(usable.map((term) => term.toLowerCase()))
  return (
    <>
      {text.split(matcher).map((part, index) =>
        lowered.has(part.toLowerCase()) ? (
          <mark key={index}>{part}</mark>
        ) : (
          <span key={index}>{part}</span>
        ),
      )}
    </>
  )
}

const INLINE_HINT = /(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\))/g

function renderInline(text: string, terms: string[]): ReactNode {
  const parts = text.split(INLINE_HINT)
  return (
    <>
      {parts.map((part, index) => {
        if (part.startsWith('**') && part.endsWith('**')) {
          return <strong key={index}>{highlightTerms(part.slice(2, -2), terms)}</strong>
        }
        if (part.startsWith('`') && part.endsWith('`')) {
          return <code key={index} className="inline-code">{part.slice(1, -1)}</code>
        }
        const link = /^\[([^\]]+)\]\(([^)]+)\)$/.exec(part)
        if (link) return <span key={index}>{link[1]}</span>
        return <span key={index}>{highlightTerms(part, terms)}</span>
      })}
    </>
  )
}

function resolveImageUrl(citation: Citation, url: string): string | null {
  if (/^(?:https?:)?\/\//i.test(url) || url.startsWith('data:')) return null
  const docPath = citation.relative_path
  if (!docPath) return null
  const normalized: string[] = []
  for (const raw of [...docPath.split('/').slice(0, -1), ...url.split('/')]) {
    const part = raw.trim()
    if (!part || part === '.') continue
    if (part === '..') {
      normalized.pop()
      continue
    }
    normalized.push(part)
  }
  if (!normalized.length) return null
  const encoded = normalized
    .map((part) => {
      try {
        return encodeURIComponent(decodeURIComponent(part))
      } catch {
        return encodeURIComponent(part)
      }
    })
    .join('/')
  return `/api/files/${encoded}`
}

function EvidenceImage({ block, citation }: {
  block: Extract<EvidenceBlock, { kind: 'image' }>
  citation: Citation
}) {
  const src = resolveImageUrl(citation, block.url)
  if (!src) {
    return (
      <p className="evidence-image-remote">
        外部图片（离线不可用）：{block.alt || block.url}
      </p>
    )
  }
  return (
    <figure className="evidence-figure">
      <img src={src} alt={block.alt} loading="lazy" />
      {block.alt && <figcaption>{block.alt}</figcaption>}
    </figure>
  )
}

function EvidenceText({
  text,
  expanded,
  terms,
  citation,
}: {
  text: string
  expanded: boolean
  terms: string[]
  citation: Citation
}) {
  const blocks = useMemo(() => splitEvidence(text), [text])
  return (
    <div className={expanded ? 'evidence-body' : 'evidence-body collapsed'}>
      {blocks.map((block, index) => {
        switch (block.kind) {
          case 'code':
            return (
              <pre key={index} className="evidence-code">
                {highlightTerms(block.text, terms)}
              </pre>
            )
          case 'heading':
            return <p key={index} className="evidence-heading">{renderInline(block.text, terms)}</p>
          case 'quote': {
            const quoteText = block.text
              .split('\n')
              .filter((line) => !/^\s*```/.test(line))
              .join('\n')
            return <blockquote key={index}>{renderInline(quoteText, terms)}</blockquote>
          }
          case 'list': {
            const items = block.text.split('\n').map((item, itemIndex) => (
              <li key={itemIndex}>{renderInline(item, terms)}</li>
            ))
            return block.ordered ? (
              <ol key={index} className="evidence-list">{items}</ol>
            ) : (
              <ul key={index} className="evidence-list">{items}</ul>
            )
          }
          case 'hr':
            return <hr key={index} className="evidence-hr" />
          case 'table': {
            const [head, ...body] = block.rows
            return (
              <table key={index} className="evidence-table">
                <thead>
                  <tr>
                    {(head ?? []).map((cell, cellIndex) => (
                      <th key={cellIndex}>{renderInline(cell, terms)}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {body.map((row, rowIndex) => (
                    <tr key={rowIndex}>
                      {row.map((cell, cellIndex) => (
                        <td key={cellIndex}>{renderInline(cell, terms)}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            )
          }
          case 'image':
            return <EvidenceImage key={index} block={block} citation={citation} />
          default:
            return <p key={index}>{renderInline(block.text, terms)}</p>
        }
      })}
    </div>
  )
}

function applyTableView(
  text: string,
  mode: 'both' | 'image' | 'text',
): string {
  if (mode === 'both' || !text.includes('.secknow-media/pdf-tables')) return text
  const lines = text.split('\n')
  if (mode === 'image') {
    return lines.filter((line) => !line.trim().startsWith('|')).join('\n')
  }
  return lines
    .filter((line) => !line.includes('.secknow-media/pdf-tables'))
    .join('\n')
}

function EvidenceCard({
  hit,
  copied,
  onCopy,
  query,
  tableView,
}: {
  hit: SearchHit
  copied: boolean
  onCopy: () => void
  query: string
  tableView: 'both' | 'image' | 'text'
}) {
  const [expanded, setExpanded] = useState(false)
  const [graphOpen, setGraphOpen] = useState(false)
  const [graph, setGraph] = useState<GraphResponse | null>(null)
  const [graphError, setGraphError] = useState<string | null>(null)
  const [continuation, setContinuation] = useState<SearchHit | null>(null)
  const [continuationError, setContinuationError] = useState<string | null>(null)
  const [continuationLoading, setContinuationLoading] = useState(false)
  const citation = hit.chunk.citation
  const location = formatLocation(citation)
  const note = hit.channels.study !== undefined
  const channels = Object.entries(hit.channels).sort((left, right) => right[1] - left[1])
  const previewUrl = pagePreviewUrl(citation)
  const terms = useMemo(() => queryTerms(query), [query])
  const displayText = useMemo(
    () => applyTableView(hit.chunk.text, tableView),
    [hit.chunk.text, tableView],
  )
  const chunkTail = hit.chunk.text.trimEnd()
  const mayContinue = Boolean(hit.chunk.next_chunk_id) &&
    /[,，:：；;([{（【\\/-]$/.test(chunkTail)

  const loadContinuation = async () => {
    if (!hit.chunk.next_chunk_id || continuationLoading) return
    setContinuationLoading(true)
    setContinuationError(null)
    try {
      setContinuation(await fetchChunk(hit.chunk.next_chunk_id))
    } catch (error) {
      setContinuationError(error instanceof Error ? error.message : '下一块加载失败。')
    } finally {
      setContinuationLoading(false)
    }
  }

  useEffect(() => {
    if (!graphOpen || graph || graphError) return
    const controller = new AbortController()
    fetchChunkGraph(hit.chunk.chunk_id, 1, controller.signal)
      .then(setGraph)
      .catch((error: unknown) => {
        if (error instanceof DOMException && error.name === 'AbortError') return
        setGraphError(error instanceof Error ? error.message : '查询子图加载失败。')
      })
    return () => controller.abort()
  }, [graph, graphError, graphOpen, hit.chunk.chunk_id])

  return (
    <article className="evidence-card">
      <header>
        <div className="rank-badge">{String(hit.rank).padStart(2, '0')}</div>
        <div className="citation-heading">
          <strong>{citation.title}</strong>
          <span className="citation-meta">
            <BookOpen size={13} />
            <span className="citation-path" title={citation.relative_path ?? undefined}>
              {citation.relative_path?.replace(/^uploads\/[a-f0-9]{64}-/, 'uploads/') ?? (note ? 'SecKnow' : '文档位置未标注')}
            </span>
            {location && location !== citation.relative_path && (
              <>
                <span className="meta-separator">·</span>
                <span className="citation-location">{location}</span>
              </>
            )}
          </span>
        </div>
        <div className="score-block">
          <span>排序分</span>
          <strong>{formatScore(hit.score)}</strong>
        </div>
      </header>
      <EvidenceText text={displayText} expanded={expanded} terms={terms} citation={citation} />
      {mayContinue && (
        <div className="evidence-continuation">
          {continuation ? (
            <>
              <div className="continuation-label">续（下一块）</div>
              <EvidenceText
                text={applyTableView(continuation.chunk.text, tableView)}
                expanded
                terms={terms}
                citation={continuation.chunk.citation}
              />
            </>
          ) : (
            <button
              className="continuation-button"
              type="button"
              onClick={() => void loadContinuation()}
              disabled={continuationLoading}
            >
              {continuationLoading ? '载入中…' : '内容可能在下一块继续 · 载入下一块'}
            </button>
          )}
          {continuationError && <span className="continuation-error">{continuationError}</span>}
        </div>
      )}
      {hit.chunk.text.length > 320 && (
        <button className="expand-button" type="button" onClick={() => setExpanded((value) => !value)}>
          {expanded ? '收起原文' : '展开原文'}
        </button>
      )}
      <footer>
        <div className="channel-list" aria-label="召回通道">
          {channels.length ? (
            channels.slice(0, 4).map(([name, score]) => (
              <span key={name}>{name === 'study' ? '学习笔记' : name}<b>{formatScore(score)}</b></span>
            ))
          ) : (
            <span>evidence</span>
          )}
        </div>
        <div className="evidence-actions">
          {previewUrl && (
            <a
              className="page-preview-link"
              href={previewUrl}
              target="_blank"
              rel="noreferrer"
            >
              <BookOpen size={14} /> 查看原页
            </a>
          )}
          {note && citation.url?.startsWith('https://') && (
            <a className="study-link" href={citation.url} target="_blank" rel="noreferrer">
              <Link2 size={14} /> 参考原文 ↗
            </a>
          )}
          <button className="copy-button" type="button" onClick={onCopy}>
            {copied ? <Check size={14} /> : <Copy size={14} />}
            {copied ? '已复制' : '复制并附出处'}
          </button>
        </div>
      </footer>
      {!note && <details className="graph-detail" onToggle={(event) => setGraphOpen(event.currentTarget.open)}>
        <summary><Network size={14} /> 查看查询子图与排名解释</summary>
        {hit.explanation && <p>{hit.explanation}</p>}
        {hit.graph_paths.map((path, pathIndex) => (
          <div className="graph-path" key={`${path.join('-')}-${pathIndex}`}>
            {path.map((part, partIndex) => (
              <span key={`${part}-${partIndex}`}>
                <b>{part}</b>{partIndex < path.length - 1 && <ArrowRight size={12} />}
              </span>
            ))}
          </div>
        ))}
        {graphOpen && !graph && !graphError && (
          <div className="graph-loading"><LoaderCircle size={14} className="spin" /> 加载查询相关子图…</div>
        )}
        {graphError && <div className="graph-error">{graphError}</div>}
        {graph && <MiniGraph graph={graph} seedId={hit.chunk.chunk_id} />}
      </details>}
    </article>
  )
}

function MiniGraph({ graph, seedId }: { graph: GraphResponse; seedId: string }) {
  const nodes = graph.nodes.slice(0, 18)
  const allowed = new Set(nodes.map((node) => node.id))
  const edges = graph.edges.filter(
    (edge) => allowed.has(edge.source) && allowed.has(edge.target),
  )
  if (!nodes.length) return <div className="graph-error">当前块没有可显示的图邻居。</div>
  const centerX = 210
  const centerY = 105
  const radiusX = 165
  const radiusY = 72
  const positioned = nodes.map((node, index) => ({
    ...node,
    x: nodes.length === 1 ? centerX : centerX + radiusX * Math.cos((index * Math.PI * 2) / nodes.length),
    y: nodes.length === 1 ? centerY : centerY + radiusY * Math.sin((index * Math.PI * 2) / nodes.length),
  }))
  const byId = new Map(positioned.map((node) => [node.id, node]))
  return (
    <div className="mini-graph">
      <svg viewBox="0 0 420 210" role="img" aria-label={`查询子图，${nodes.length} 个节点，${edges.length} 条边`}>
        {edges.map((edge) => {
          const source = byId.get(edge.source)
          const target = byId.get(edge.target)
          if (!source || !target) return null
          return <line key={edge.id} x1={source.x} y1={source.y} x2={target.x} y2={target.y} />
        })}
        {positioned.map((node) => {
          const label = node.label || node.name || node.title || node.kind || node.id
          const seed = node.id === seedId
          return (
            <g key={node.id} transform={`translate(${node.x} ${node.y})`}>
              <circle r={seed ? 11 : 8} className={seed ? 'seed' : ''} />
              <title>{label}</title>
              <text y={18}>{label.length > 18 ? `${label.slice(0, 17)}…` : label}</text>
            </g>
          )
        })}
      </svg>
      <span>显示 {nodes.length}/{graph.nodes.length} 个节点 · {edges.length} 条关系</span>
    </div>
  )
}

function pendingJob(jobId: string): IndexJob {
  return { job_id: jobId, status: 'queued', progress: 0, stage: null, error: null }
}

const importStages: Record<string, string> = {
  indexing: '正在更新全文索引…',
  embedding: '正在生成语义向量…',
  graph: '正在更新文档关联…',
  publishing: '正在保存索引…',
}

function importFeedback(job: IndexJob | null, pollError: boolean, searchable: boolean) {
  if (pollError) return '暂时无法读取入库进度。'
  switch (job?.status) {
    case 'failed': return '入库失败，请检查文件。'
    case 'queued': return '任务已排队，等待处理。'
    case 'running': return importStages[job.stage ?? ''] ?? '正在解析文档…'
    case 'succeeded':
      if (job.error) return '部分文件已入库，其余文件处理失败。'
      if (job.stage?.startsWith('completed-with-')) return '已入库，部分内容或索引需要检查。请查看文档质量记录。'
      return '入库完成，可以检索了。'
    default: return searchable ? '所选文件已在知识库中。' : ''
  }
}

function rememberJob(id: string | null) {
  try {
    if (id) sessionStorage.setItem('secknow.indexJob', id)
    else sessionStorage.removeItem('secknow.indexJob')
  } catch {
    // A browser that disables storage can still poll the current upload.
  }
}

function SourcesView({ onSearch, incoming, consumed }: {
  onSearch: () => void; incoming: File[] | null; consumed: () => void
}) {
  const [sources, setSources] = useState<GovernedSource[]>([])
  const [documents, setDocuments] = useState<DocumentSummary[]>([])
  const [selectedDocumentId, setSelectedDocumentId] = useState('')
  const [audit, setAudit] = useState<DocumentPageAudit | null>(null)
  const [attentionOnly, setAttentionOnly] = useState(true)
  const [auditLoading, setAuditLoading] = useState(true)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [job, setJob] = useState<IndexJob | null>(() => {
    try {
      const id = sessionStorage.getItem('secknow.indexJob')
      return id ? pendingJob(id) : null
    } catch { return null }
  })
  const [uploading, setUploading] = useState(false)
  const [duplicates, setDuplicates] = useState(0)
  const [pollError, setPollError] = useState(false)

  useEffect(() => {
    const controller = new AbortController()
    Promise.all([fetchSources(controller.signal), fetchDocuments(controller.signal, false)])
      .then(([manifest, nextDocuments]) => {
        setSources(manifest.sources)
        setDocuments(nextDocuments)
        setSelectedDocumentId((current) => current || nextDocuments[0]?.source_id || '')
      })
      .catch((reason: unknown) => {
        if (reason instanceof DOMException && reason.name === 'AbortError') return
        setError(reason instanceof Error ? reason.message : '知识源状态加载失败。')
      })
      .finally(() => setLoading(false))
    return () => controller.abort()
  }, [])

  useEffect(() => {
    if (!job || !['queued', 'running'].includes(job.status)) return
    if (pollError) return
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      fetchJob(job.job_id, controller.signal)
        .then(next => {
          if (controller.signal.aborted) return
          if (!['queued', 'running'].includes(next.status)) rememberJob(null)
          setJob(next)
        })
        .catch((reason: unknown) => {
          if (reason instanceof DOMException && reason.name === 'AbortError') return
          setPollError(true)
        })
    }, 1000)
    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [job, pollError])

  useEffect(() => {
    if (job?.status !== 'succeeded') return
    const controller = new AbortController()
    fetchDocuments(controller.signal, false)
      .then((nextDocuments) => {
        setDocuments(nextDocuments)
        setSelectedDocumentId((current) => current || nextDocuments[0]?.source_id || '')
      })
      .catch((reason: unknown) => {
        if (reason instanceof DOMException && reason.name === 'AbortError') return
        setError(reason instanceof Error ? reason.message : '已完成索引，但文档状态刷新失败。')
      })
    return () => controller.abort()
  }, [job?.status, job?.job_id])

  useEffect(() => {
    if (!selectedDocumentId) return
    const controller = new AbortController()
    fetchDocumentPageAudit(
      selectedDocumentId,
      attentionOnly,
      0,
      100,
      controller.signal,
    )
      .then(setAudit)
      .catch((reason: unknown) => {
        if (reason instanceof DOMException && reason.name === 'AbortError') return
        setError(reason instanceof Error ? reason.message : '逐页质量审计加载失败。')
      })
      .finally(() => setAuditLoading(false))
    return () => controller.abort()
  }, [attentionOnly, selectedDocumentId])

  const loadMoreAudit = async () => {
    if (!audit || auditLoading) return
    setAuditLoading(true)
    setError(null)
    try {
      const next = await fetchDocumentPageAudit(
        audit.source_id,
        attentionOnly,
        audit.pages.length,
        audit.limit,
      )
      setAudit({ ...next, pages: [...audit.pages, ...next.pages] })
    } catch (reason: unknown) {
      setError(reason instanceof Error ? reason.message : '更多页质量记录加载失败。')
    } finally {
      setAuditLoading(false)
    }
  }

  const startIndex = async () => {
    setError(null)
    setDuplicates(0)
    setPollError(false)
    try {
      const next = await enqueueIndex()
      rememberJob(next.job_id)
      setJob(next)
    } catch (reason: unknown) {
      setError(reason instanceof Error ? reason.message : '索引作业创建失败。')
    }
  }
  const onUpload = async (selected: File[]) => {
    if (!selected.length) return
    setUploading(true)
    setDuplicates(0)
    setPollError(false)
    setJob(null)
    setError(null)
    try {
      const result = await uploadDocuments(selected)
      setDuplicates(result.duplicates)
      rememberJob(result.job_id)
      if (result.job_id) {
        setJob(pendingJob(result.job_id))
      } else if (result.status !== 'indexed') {
        setError('文件已保存，请点击增量索引完成入库。')
      }
    } catch (reason: unknown) {
      setError(reason instanceof Error ? reason.message : '文件上传失败。')
    } finally {
      setUploading(false)
    }
  }
  const receiveFiles = useEffectEvent((files: File[]) => {
    consumed()
    if (uploading || (job && ['queued', 'running'].includes(job.status) && !pollError)) {
      setError('请等待上次入库结束，再拖入下一批文件。')
      return
    }
    void onUpload(files)
  })
  useEffect(() => {
    if (!incoming) return
    const timer = window.setTimeout(() => receiveFiles(incoming), 0)
    return () => window.clearTimeout(timer)
  }, [incoming])
  const defaultSources = sources.filter((source) => source.risk_state === 'default')
  const activeDocumentCount = documents.filter((document) => document.active).length
  const quarantinedSources = sources.filter((source) => source.risk_state === 'quarantine')
  const publishedCount = sources.filter((source) => source.current_snapshot).length
  const indexing = job && ['queued', 'running'].includes(job.status) && !pollError
  const searchable = job?.status === 'succeeded' || (!job && duplicates > 0 && !error)
  const feedback = importFeedback(job, pollError, searchable)

  return (
    <div className="section-page sources-page">
      <section className="section-heading">
        <div>
          <span className="page-kicker">KNOWLEDGE FOUNDATION</span>
          <h1>知识源</h1>
          <p>本地文档与受治理公开资料共同构成检索底座；网络获取始终需要独立的显式操作。</p>
        </div>
        <div className="governance-badge"><ShieldCheck size={17} /> 来源治理已启用</div>
      </section>

      <div className="source-grid">
        <article className="source-card primary-source">
          <header>
            <span className="source-icon"><BookOpen size={20} /></span>
            <span className="source-state local"><span /> LOCAL CORPUS</span>
          </header>
          <h2>本地安全资料库</h2>
          <p>支持 PDF、DOCX、Markdown、源码、日志与数据文本。每批最多 20 份，自动拆分、去重和索引。</p>
          <ul>
            <li><Check size={14} /> 已索引 {activeDocumentCount} 份文档，共 {documents.length} 份</li>
            <li><Check size={14} /> Python AST 只解析、不执行</li>
            <li><Check size={14} /> 原始文件始终保留版本哈希</li>
          </ul>
          <div className="source-actions">
            <label className="source-action drop-label" aria-label="上传本地文档">
              {uploading || indexing ? <LoaderCircle size={14} className="spin" /> : <Upload size={14} />}
              {uploading ? '上传中…' : indexing ? '正在入库…' : '拖入文件或点击上传文档'}
              <input type="file" multiple accept=".pdf,.docx,.txt,.text,.py,.md,.markdown,.json,.jsonl,.csv,.tsv,.log,.yaml,.yml,.rst,.sql,.c,.cpp,.java,.js,.ts,.go,.rs" onChange={e => {
                void onUpload(Array.from(e.target.files ?? []))
                e.target.value = ''
              }} disabled={uploading || Boolean(indexing)} />
            </label>
            <button className="source-action secondary" type="button" onClick={startIndex} disabled={Boolean(indexing) || uploading}>
              <Database size={14} />开始增量索引
            </button>
          </div>
          {(error || feedback || job?.error) && (
            <div className="import-result" role="status">
              {error || feedback}
              {duplicates > 0 && job && <span> 已跳过 {duplicates} 个重复文件。</span>}
              {job?.error && <span className="import-failure">{job.error.replace(/[a-f0-9]{64}-/g, '')}</span>}
              {searchable && <button type="button" onClick={onSearch}>去检索 <ArrowRight size={12} /></button>}
              {pollError && <button type="button" onClick={() => setPollError(false)}>重新查询进度</button>}
            </div>
          )}
          <div className="source-foot"><span>目录</span><code>book/</code></div>
        </article>

        <article className="source-card">
          <header>
            <span className="source-icon blue"><Database size={20} /></span>
            <span className="source-state governed"><span /> GOVERNED</span>
          </header>
          <h2>权威漏洞数据</h2>
          <p>manifest 中 {defaultSources.length} 个默认来源；已有 {publishedCount} 个活动快照。</p>
          <div className="tag-cloud">
            {defaultSources.slice(0, 6).map((source) => <span key={source.id}>{source.id.toUpperCase()}</span>)}
          </div>
          <div className="source-foot"><span>策略</span><strong>白名单 · 哈希 · 许可证</strong></div>
        </article>

        <article className="source-card">
          <header>
            <span className="source-icon purple"><GitFork size={20} /></span>
            <span className="source-state quarantine"><span /> QUARANTINED</span>
          </header>
          <h2>公开安全仓库</h2>
          <p>{quarantinedSources.length} 个来源要求隔离或人工确认；脚本与二进制不会被执行。</p>
          <ul>
            <li><Check size={14} /> 不运行 Git hook 或仓库代码</li>
            <li><Check size={14} /> 内容哈希与来源版本绑定</li>
            <li><Check size={14} /> 未知许可证默认拒绝发布</li>
          </ul>
          <div className="source-foot"><span>网络</span><strong>离线时完全禁用</strong></div>
        </article>
      </div>

      <section className="audit-panel" aria-labelledby="page-audit-title">
        <div className="audit-heading">
          <div>
            <span className="capability-icon cyan"><FileSearch size={19} /></span>
            <div>
              <h2 id="page-audit-title">逐页提取质量</h2>
              <p>坏文本页不会进入检索；即使 OCR 尚未安装，也可以打开原始 PDF 页核对。</p>
            </div>
          </div>
          <label className="audit-filter">
            <input
              type="checkbox"
              checked={attentionOnly}
              onChange={(event) => {
                setAuditLoading(true)
                setAttentionOnly(event.target.checked)
              }}
            />
            仅显示需关注页
          </label>
        </div>
        <label className="audit-document-select">
          <span>文档</span>
          <select
            value={selectedDocumentId}
            onChange={(event) => {
              setAuditLoading(true)
              setSelectedDocumentId(event.target.value)
            }}
          >
            {documents.map((document) => (
              <option value={document.source_id} key={`${document.source_id}:${document.version_id}`}>
                {document.title}{document.active ? '' : ' · 待 OCR'}
              </option>
            ))}
          </select>
        </label>

        {audit && (
          <div className="audit-stats" aria-label="页质量计数">
            <span><b>{audit.counts.total}</b>总页数</span>
            <span className="native"><b>{audit.counts.native + audit.counts.ocr}</b>可索引</span>
            <span className="required"><b>{audit.counts.ocr_required}</b>待 OCR</span>
            <span className="quarantine"><b>{audit.counts.quarantine}</b>已隔离</span>
          </div>
        )}

        {auditLoading && !audit ? (
          <div className="audit-empty"><LoaderCircle size={16} className="spin" /> 读取逐页审计…</div>
        ) : audit && audit.pages.length > 0 ? (
          <div className="audit-page-list">
            {audit.pages.map((page) => {
              const preview = pageAuditPreviewUrl(audit.relative_path, page.page)
              return (
                <article className={`audit-page-row ${page.indexable ? 'indexable' : 'attention'}`} key={page.page}>
                  <div className="audit-page-number"><small>PAGE</small><strong>{page.page}</strong></div>
                  <div className="audit-page-copy">
                    <div>
                      <strong>{page.indexable ? '可索引' : page.disposition === 'quarantine' ? '已隔离' : '待 OCR'}</strong>
                      <span>{page.parser} · 置信度 {Math.round(page.extraction_confidence * 100)}%</span>
                    </div>
                    {page.diagnostics.length > 0 && <p>{page.diagnostics.join(' · ')}</p>}
                  </div>
                  {preview && (
                    <a href={preview} target="_blank" rel="noreferrer" className="audit-preview-link">
                      <Link2 size={13} /> 查看原页
                    </a>
                  )}
                </article>
              )
            })}
          </div>
        ) : audit ? (
          <div className="audit-empty">
            <CircleCheck size={16} /> {attentionOnly ? '当前文档没有需关注页。' : '当前文档没有逐页审计记录。'}
          </div>
        ) : (
          <div className="audit-empty">尚无可读取的文档审计。</div>
        )}

        {audit && audit.pages.length < audit.total_matching && (
          <button className="audit-load-more" type="button" onClick={loadMoreAudit} disabled={auditLoading}>
            {auditLoading && <LoaderCircle size={13} className="spin" />}
            继续加载（{audit.pages.length}/{audit.total_matching}）
          </button>
        )}
      </section>

      <section className="pipeline-panel">
        <div className="pipeline-copy">
          <span className="capability-icon cyan"><Layers3 size={19} /></span>
          <div><h2>不可变快照管线</h2><p>外部内容只有经过完整校验后，才会原子切换为活动版本。</p></div>
        </div>
        <div className="pipeline-flow" aria-label="来源处理流程">
          {['白名单', '隔离区', '规范化', '去重', '索引', '发布'].map((step, index) => (
            <span key={step}><b>{String(index + 1).padStart(2, '0')}</b>{step}{index < 5 && <ArrowRight size={13} />}</span>
          ))}
        </div>
        <div className="source-catalog">
          {loading ? (
            <span><LoaderCircle size={14} className="spin" /> 读取来源清单…</span>
          ) : sources.map((source) => (
            <span key={source.id}>
              <b>{source.name}</b>
              <small>{source.license.expression} · {source.current_snapshot?.source_revision ?? '未发布'}</small>
            </span>
          ))}
        </div>
      </section>

      {!error && (
        <div className="sources-note">
          <CircleAlert size={16} />
          <p>此页只读取本地清单与控制面。点击索引会处理 book/，不会下载公开来源或启动生成式模型。</p>
        </div>
      )}
    </div>
  )
}

interface SettingsViewProps {
  mode: RuntimeMode
  setMode: (value: RuntimeMode) => void
  serverMode: RuntimeMode
  onReady: (active: boolean) => void
  topK: number
  setTopK: (value: number) => void
  capabilities: Record<string, boolean>
}

function SettingsView({
  mode,
  setMode,
  serverMode,
  onReady,
  topK,
  setTopK,
  capabilities,
}: SettingsViewProps) {
  return (
    <div className="section-page settings-page">
      <section className="section-heading">
        <div>
          <span className="page-kicker">RUNTIME POLICY</span>
          <h1>运行设置</h1>
          <p>检索方式可随时切换。模型只在你点击安装后下载，配置保存在本机。</p>
        </div>
      </section>

      <section className="settings-section" aria-labelledby="runtime-mode-title">
        <div className="settings-section-heading">
          <div><h2 id="runtime-mode-title">检索运行模式</h2><p>选择与当前资源及比赛规则匹配的能力边界。</p></div>
          <span className="required-label">当前：{MODE_DETAILS[mode].label}</span>
        </div>
        <div className="mode-grid">
          {(Object.keys(MODE_DETAILS) as RuntimeMode[]).filter(value => value !== 'llm').map((value) => {
            const detail = MODE_DETAILS[value]
            const Icon = detail.icon
            const selected = mode === value
            const unavailable = MODE_CAPABILITY[value] > MODE_CAPABILITY[serverMode]
            return (
              <button
                key={value}
                type="button"
                className={selected ? 'mode-card selected' : 'mode-card'}
                aria-pressed={selected}
                disabled={unavailable}
                onClick={() => setMode(value)}
              >
                <span className="mode-card-icon"><Icon size={20} /></span>
                <span className="mode-card-copy"><strong>{detail.label}</strong><small>{detail.description}</small></span>
                <span className="radio-mark">{selected && <Check size={13} />}</span>
              </button>
            )
          })}
        </div>
      </section>

      <section className="settings-section" aria-labelledby="capability-title">
        <div className="settings-section-heading">
          <div><h2 id="capability-title">实际运行能力</h2><p>这里反映当前机器上已安装并可被离线运行时加载的组件，而不是配置开关。</p></div>
        </div>
        <div className="capability-grid">
          {([
            ['llamaindex', 'LlamaIndex 统一解析'],
            ['unstructured', 'Unstructured 文档结构'],
            ['tree_sitter', 'tree-sitter 代码结构'],
            ['bge_m3', 'BAAI bge-m3 向量'],
            ['reranker', 'bge-reranker 重排'],
            ['tesseract', 'Tesseract 离线 OCR'],
            ['milvus_driver', 'Milvus 混合索引驱动'],
            ['neo4j_driver', 'Neo4j 图存储驱动'],
            ['deterministic_reasoning', 'NetworkX 确定性推理图'],
          ] as [string, string][]).map(([key, label]) => {
            const ready = capabilities[key] === true
            return <span className={ready ? 'state-badge on' : 'state-badge'} key={key}><span />{label} · {ready ? '可用' : '未就绪'}</span>
          })}
        </div>
      </section>

      <ModelSetup strict={serverMode === 'strict-lexical'} onReady={onReady} />

      <section className="settings-section retrieval-settings" aria-labelledby="result-count-title">
        <div className="settings-section-heading">
          <div><h2 id="result-count-title">返回证据数量</h2><p>控制单次请求的 top_k，较大值会增加重排和阅读成本。</p></div>
          <output htmlFor="top-k-slider">{topK} 条</output>
        </div>
        <div className="slider-wrap">
          <span>1</span>
          <input
            id="top-k-slider"
            type="range"
            min="1"
            max="30"
            value={topK}
            onChange={(event) => setTopK(Number(event.target.value))}
            style={{ '--slider-value': `${((topK - 1) / 29) * 100}%` } as React.CSSProperties}
          />
          <span>30</span>
        </div>
      </section>

      <aside className="competition-callout">
        <span><TerminalSquare size={20} /></span>
        <div><strong>比赛前检查</strong><p>切换到“严格词法”或“竞赛模式”，确认 当前使用自研推理，并遵守赛事对嵌入模型的具体定义。</p></div>
      </aside>
    </div>
  )
}

export default App
