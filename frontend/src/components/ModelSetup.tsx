import { useEffect, useState } from 'react'
import { Cpu, Download, LoaderCircle, Plug, Save } from 'lucide-react'

type Draft = { base_url: string; model: string; enabled: boolean }
type Setup = {
  bge_ready: boolean
  edge_installed: boolean
  install: 'idle' | 'running' | 'done' | 'failed'
}
const edge = { base_url: 'http://127.0.0.1:18780/v1', model: 'edge0', enabled: true }

async function call<T>(path: string, method = 'GET', body?: object): Promise<T> {
  const response = await fetch('/api/' + path, {
    method, cache: 'no-store',
    headers: { 'Content-Type': 'application/json', 'X-SecKnow-Setup': '1' },
    body: body && JSON.stringify(body),
  })
  const data = await response.json()
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : '请检查模型名称和服务地址。')
  return data
}

export default function ModelSetup({ onReady, strict }: { onReady: (active: boolean) => void; strict: boolean }) {
  const [draft, setDraft] = useState<Draft>(edge)
  const [setup, setSetup] = useState<Setup | null>(null)
  const [busy, setBusy] = useState('')
  const [feedback, setFeedback] = useState('')
  const [error, setError] = useState('')
  useEffect(() => {
    let active = true
    void Promise.all([call<Setup>('setup'), call<Draft>('llm/config')]).then(([info, initial]) => {
      if (!active) return
      setSetup(info)
      setDraft({ model: initial.model, base_url: initial.base_url, enabled: initial.enabled })
    }).catch(() => { if (active) setError('无法读取本机配置，请通过工作台地址访问。') })
    return () => { active = false }
  }, [])
  useEffect(() => {
    if (setup?.install !== 'running') return
    const timer = window.setInterval(() => {
      void call<Setup>('setup').then(setSetup).catch(() => setError('正在等待本机服务恢复。'))
    }, 3000)
    return () => window.clearInterval(timer)
  }, [setup?.install])

  async function act(label: string, task: () => Promise<string>) {
    setBusy(label)
    setError('')
    setFeedback('')
    try { setFeedback(await task()) }
    catch (e) { setError(e instanceof Error ? e.message : '操作失败，请检查本机服务。') }
    finally { setBusy('') }
  }
  const clean = { ...draft, model: draft.model.trim(), base_url: draft.base_url.trim().replace(/\/+$/, '') }
  async function save(config: Draft) {
    const result = await call<{ active: boolean }>('llm/config', 'PUT', config)
    setDraft(config)
    onReady(result.active)
    return result.active ? '配置已保存，可在查询页切换至 LLM 推理。' : '已关闭 LLM，使用自研推理。'
  }
  const ready = Boolean(clean.model && clean.base_url)
  return (
    <section className="settings-section setup-panel" aria-label="模型设置">
      <h2>本机模型</h2>
      <p>自研推理可独立使用。语义模型用于补充召回，LLM 负责依据检索结果整理回答。</p>
      <div className="setup-field">
        <strong>BGE-M3 · 语义检索</strong>
        <span>{setup?.bge_ready ? '已安装' : '可选'}</span>
      </div>
      <p>首次安装会联网下载模型与依赖。已安装时可为现有文档补建向量索引，大型库会花费较长时间。</p>
      <button type="button" className="setup-action" disabled={!setup || Boolean(busy) || setup.install === 'running'}
        onClick={() => {
          if (!window.confirm('允许安装所需依赖并为本机资料建立语义索引？首次下载需要数 GB 空间。')) return
          void act('准备语义模型', async () => {
            setSetup(await call<Setup>('setup/semantic', 'POST'))
            return ''
          })
        }}>
        <Download size={15} />{setup?.install === 'running' ? '正在配置…' : setup?.bge_ready ? '补建向量索引' : '安装 BGE-M3'}
      </button>
      {setup?.install === 'done' && <p role="status">配置完成。首次安装后请重启工作台，选择混合检索。</p>}
      {setup?.install === 'failed' && <p role="alert">配置失败，请检查 logs/semantic-setup.log。</p>}
      <div className="setup-field"><strong>Edge0 · 本地 LLM</strong>
        <span>{setup?.edge_installed ? '已发现本机引擎' : '可用已有服务'}</span>
      </div>
      {strict ? <p>服务端已锁定为严格词法检索，不允许请求生成模型。</p> : <>
        <p>已有 Edge0 权重和引擎时，双击根目录的 Configure-Edge0.cmd 选择文件。也可填写已有的本机兼容服务。</p>
        <button type="button" className="setup-action" disabled={Boolean(busy)}
          onClick={() => void act('启动并测试 Edge0', async () => {
            const info = await call<Pick<Draft,'base_url'|'model'>>('setup/edge', 'POST')
            const next = { ...edge, ...info }
            setDraft(next)
            await call('setup/test', 'POST', next)
            return save(next)
          })}><Cpu size={15} />启动并启用 Edge0</button>
        <fieldset className="setup-inputs" disabled={Boolean(busy)}>
          <label>本机服务地址<input type="url" value={draft.base_url} onChange={e => setDraft({...draft, base_url: e.target.value})} /></label>
          <label>模型名称<input value={draft.model} onChange={e => setDraft({...draft, model: e.target.value})} /></label>
        </fieldset>
        <div className="setup-buttons">
          <button type="button" disabled={!ready || Boolean(busy)} onClick={() => void act('发送测试请求', async () => {
            await call('setup/test', 'POST', clean)
            return '模型已响应测试请求。'
          })}><Plug size={15} />测试连接</button>
          <button type="button" disabled={!ready || Boolean(busy)} onClick={() => void act('保存设置', () => save({...clean,enabled:true}))}>
            <Save size={15} />保存并启用</button>
          {draft.enabled && <button type="button" disabled={Boolean(busy)} onClick={() => void act('关闭生成', () => save({...clean,enabled:false}))}>关闭 LLM</button>}
        </div>
      </>}
      {busy && <p role="status"><LoaderCircle className="spin" size={15} /> {busy}…</p>}
      {feedback && <p role="status">{feedback}</p>}
      {error && <p role="alert">{error}</p>}
    </section>
  )
}
