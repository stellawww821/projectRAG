import React, { useState, useRef, useEffect } from 'react';

type StepStatus = 'pending' | 'processing' | 'success' | 'error';

const PIPELINE_TABS = [
  '上传至云端', 
  '排队中', 
  '文本解析 (Partitioning)', 
  '智能分块 (Chunking)', 
  'AI摘要提取 (Summarisation)', 
  '向量化与存储', 
  '查看切片结果'
];

interface Chunk {
  id: number;
  type: 'text' | 'image' | 'table';
  content: string;
  raw_text: string;
  tables: string[];
  images: string[];
  char_count: number;
}

export default function App() {
  const [file, setFile] = useState<File | null>(null);
  
  // View states
  const [showPipeline, setShowPipeline] = useState(false);
  const [activePipelineTab, setActivePipelineTab] = useState('文本解析 (Partitioning)');
  const [activeKbTab, setActiveKbTab] = useState('Documents');

  // Pipeline Data
  const [isIngestFinished, setIsIngestFinished] = useState(false);
  const [logs, setLogs] = useState<string[]>([]);
  const [elementsCounts, setElementsCounts] = useState({ text: 0, images: 0, tables: 0, titles: 0, other: 0 });
  
  // Track individual step statuses
  const [stepStatuses, setStepStatuses] = useState<Record<string, StepStatus>>({
    'partitioning': 'pending',
    'chunking': 'pending',
    'summarising': 'pending',
    'vector_store': 'pending'
  });

  // Advanced States
  const [chunkStats, setChunkStats] = useState({ atomic_elements: 0, chunks_created: 0, avg_size: 0 });
  const [summaryProgress, setSummaryProgress] = useState({ current: 0, total: 0 });
  const [serverChunks, setServerChunks] = useState<Chunk[]>([]);
  const [selectedChunk, setSelectedChunk] = useState<Chunk | null>(null);
  const [chunkFilter, setChunkFilter] = useState('All');
  const [searchQuery, setSearchQuery] = useState('');

  // Chat
  const [query, setQuery] = useState('');
  const [chatLog, setChatLog] = useState<{role: 'user'|'bot', content: string}[]>([]);
  const [isChatting, setIsChatting] = useState(false);
  const [showLogs, setShowLogs] = useState(false);
  const logEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    logEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [logs]);

  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      const selected = e.target.files[0];
      setFile(selected);
      startIngestion(selected);
    }
  };

  const startIngestion = async (selectedFile: File) => {
    setShowPipeline(true);
    setIsIngestFinished(false);
    setShowLogs(true); // 开始时自动打开日志
    setLogs([]);
    setServerChunks([]);
    setSelectedChunk(null);
    setChunkStats({ atomic_elements: 0, chunks_created: 0, avg_size: 0 });
    setSummaryProgress({ current: 0, total: 0 });
    
    // Initial state
    setActivePipelineTab('上传至云端');

    const formData = new FormData();
    formData.append('document', selectedFile);

    try {
      const response = await fetch('http://localhost:3001/api/ingest', {
        method: 'POST',
        body: formData,
      });

      if (!response.body) throw new Error("No response body");

      const reader = response.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n\n');
        buffer = lines.pop() || ''; // 最后一个可能是不完整行，存入 buffer 待下次拼接
        
        for (const line of lines) {
          const trimmedLine = line.trim();
          if (trimmedLine.startsWith('data: ')) {
             try {
              const data = JSON.parse(trimmedLine.substring(6));
              
              if (data.msg) {
                setLogs(prev => [...prev, data.msg]);
              }

              if (data.step === 'init') {
                 if (data.status === 'started') setActivePipelineTab('上传至云端');
                 if (data.status === 'processing') setActivePipelineTab('排队中');
              } else if (data.step) {
                 // 核心修复：更新每一步的真实执行状态
                 setStepStatuses(prev => ({ ...prev, [data.step]: data.status }));

                 if (data.step === 'partitioning') {
                    setActivePipelineTab('文本解析 (Partitioning)');
                    if(data.status === 'success' && data.counts) {
                        setElementsCounts(data.counts);
                    }
                 } else if (data.step === 'chunking') {
                    setActivePipelineTab('智能分块 (Chunking)');
                    if (data.status === 'success' && data.stats) {
                      setChunkStats(data.stats);
                    }
                 } else if (data.step === 'summarising') {
                    setActivePipelineTab('AI摘要提取 (Summarisation)');
                    if (data.total) {
                      setSummaryProgress({ current: data.current || 0, total: data.total });
                    }
                 } else if (data.step === 'vector_store') {
                    setActivePipelineTab('向量化与存储');
                 } else if (data.step === 'done') {
                    if(data.status === 'success') {
                        setIsIngestFinished(true);
                        setActivePipelineTab('查看切片结果');
                        if (data.chunks) {
                          setServerChunks(data.chunks);
                          setSelectedChunk(data.chunks[0]);
                        }
                    }
                 } else if (data.step === 'error') {
                    setLogs(prev => [...prev, `❌ ERROR: ${data.error || 'Unknown error'}`]);
                 }
              }
            } catch(e) {
              console.error("Failed to parse SSE line:", line, e);
            }
          }
        }
      }
    } catch (e: any) {
      console.error(e);
      setLogs(prev => [...prev, `❌ 系统错误: ${e.message}`]);
    }
  };

  const handleChat = async () => {
    if (!query) return;
    setChatLog(prev => [...prev, { role: 'user', content: query }]);
    const currentQuery = query;
    setQuery('');
    setIsChatting(true);
    setChatLog(prev => [...prev, { role: 'bot', content: '...' }]);

    try {
      const response = await fetch('http://localhost:3001/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: currentQuery })
      });

      if (!response.body) return;
      const reader = response.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let currentAnswer = "";
      let buffer = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n\n');
        buffer = lines.pop() || '';

        for (const line of lines) {
          const trimmedLine = line.trim();
          if (trimmedLine.startsWith('data: ')) {
            try {
              const data = JSON.parse(trimmedLine.substring(6));
              if (data.step === 'chat_generation' && data.status === 'success') {
                 currentAnswer = data.answer;
                 setChatLog(prev => {
                    const newLog = [...prev];
                    newLog[newLog.length - 1] = { role: 'bot', content: currentAnswer };
                    return newLog;
                 });
              }
            } catch(e) {
              console.error("Failed to parse chat SSE line:", line, e);
            }
          }
        }
      }
    } catch(e) {} finally {
      setIsChatting(false);
    }
  };

  const showNotImplemented = () => {
    alert("该功能正在开发中！请专心测试核心 RAG 管道功能 🚀");
  };

  // View Chunks Filters
  const filteredChunks = serverChunks.filter(c => {
    const matchFilter = chunkFilter === 'All' || c.type.toLowerCase() === chunkFilter.toLowerCase();
    const matchSearch = searchQuery === '' || c.content.toLowerCase().includes(searchQuery.toLowerCase());
    return matchFilter && matchSearch;
  });

  return (
    <div className="dashboard">
      <div className="sidebar">
        <div className="brand">
          <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5"/></svg>
          VortexSlate
        </div>
        <button className="btn" style={{ marginBottom: '2rem' }} onClick={showNotImplemented}>+ 新建工作区</button>
        <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: '1rem', textTransform: 'uppercase', letterSpacing: '1px' }}>项目列表</div>
      </div>

      <div className="main-content">
        <div className="top-header">
          <div>
            <h1>文档问答研发组</h1>
            <p>基于多模态大模型的企业级解析管线</p>
          </div>
          <button className="btn" onClick={() => document.querySelector('.chat-input-container input')?.focus()}>+ 新建对话</button>
        </div>

        <div className="chat-area">
          {chatLog.length === 0 ? (
            <div className="empty-state">
              <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1" strokeLinecap="round" strokeLinejoin="round" style={{color: 'var(--text-muted)', marginBottom: '1rem'}}><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path></svg>
              <h3 style={{marginBottom: '0.5rem', color: '#fff'}}>暂无对话记录</h3>
              <p style={{fontSize: '0.875rem', maxWidth: '300px', margin: '0 auto 1.5rem'}}>开启你的第一次对话，通过 AI 助手深度分析你上传的文档并获取详尽洞察。</p>
              <button className="btn btn-primary" style={{margin: '0 auto'}} onClick={() => document.querySelector('.chat-input-container input')?.focus()}>+ 开启首次对话</button>
            </div>
          ) : (
            <div className="chat-messages">
               {chatLog.map((msg, idx) => (
                  <div key={idx} style={{ 
                    padding: '1rem', 
                    backgroundColor: msg.role === 'bot' ? 'var(--bg-panel)' : 'transparent',
                    border: msg.role === 'bot' ? '1px solid var(--border-color)' : 'none',
                    borderRadius: '8px'
                  }}>
                    <strong style={{display: 'block', marginBottom: '0.5rem', color: msg.role === 'user' ? '#fff' : 'var(--accent)'}}>{msg.role === 'user' ? '你' : 'Vortex AI 助手'}</strong>
                    <div style={{whiteSpace: 'pre-wrap', fontSize: '0.875rem', lineHeight: '1.6'}}>{msg.content}</div>
                  </div>
                ))}
            </div>
          )}

          {(isIngestFinished || chatLog.length > 0) && (
             <div className="chat-input-container">
               <input 
                  value={query} 
                  onChange={e => setQuery(e.target.value)} 
                  placeholder="请输入您的问题... (例如: Transformer有几个注意力头?)" 
                  onKeyDown={e => e.key === 'Enter' && handleChat()}
               />
               <button className="btn btn-primary" onClick={handleChat} disabled={isChatting}>{isChatting ? '思考中...' : '发送请求'}</button>
             </div>
          )}
        </div>
      </div>

      <div className="right-sidebar">
        <div className="kb-header">
           <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" style={{color: 'var(--accent)'}}><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline><line x1="16" y1="13" x2="8" y2="13"></line><line x1="16" y1="17" x2="8" y2="17"></line><polyline points="10 9 9 9 8 9"></polyline></svg>
           知识库面板
        </div>
        <div className="kb-tabs">
          <div className={`kb-tab ${activeKbTab === 'Documents' ? 'active' : ''}`} onClick={() => setActiveKbTab('Documents')}>私有文档</div>
          <div className={`kb-tab ${activeKbTab === 'Settings' ? 'active' : ''}`} onClick={() => setActiveKbTab('Settings')}>全局设置</div>
        </div>
        
        {activeKbTab === 'Documents' ? (
          <div className="kb-content">
             <p style={{fontSize: '0.875rem', fontWeight: 500, marginBottom: '1rem'}}>添加数据源</p>
             <input type="file" onChange={handleFileChange} ref={fileInputRef} hidden accept="application/pdf" />
             <div className="upload-area" onClick={() => fileInputRef.current?.click()}>
                <div className="upload-icon">↑</div>
                <div className="upload-text">点击浏览或将文件拖拽于此</div>
                <div className="upload-hint">支持 PDF, DOCX, CSV • 最大 50MB</div>
             </div>
             <div style={{textAlign: 'center', color: 'var(--text-muted)', fontSize: '0.75rem', margin: '1rem 0'}}>或者</div>
             <input className="btn" style={{width: '100%', textAlign: 'left', cursor: 'text'}} placeholder="🌐 粘贴目标网页网址" onClick={showNotImplemented} readOnly />
             <div style={{marginTop: '2rem'}}>
               <p style={{fontSize: '0.875rem', fontWeight: 500, marginBottom: '1rem'}}>已接入源节点</p>
               {file && isIngestFinished && (
                 <div style={{display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: '0.875rem', padding: '0.6rem', backgroundColor: 'var(--bg-panel)', borderRadius: '6px', border: '1px solid var(--border-color)'}}>
                   <span style={{whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis', maxWidth: '180px'}}>📄 {file.name}</span>
                   <span style={{color: 'var(--success)', fontSize: '0.75rem', fontWeight: 'bold'}}>已索引</span>
                 </div>
               )}
             </div>
          </div>
        ) : (
          <div className="kb-content">
             <div style={{color: 'var(--text-muted)', fontSize: '0.875rem', textAlign: 'center', marginTop: '2rem'}}>设置面板暂无配置项</div>
          </div>
        )}
      </div>

      {showPipeline && (
        <div className="pipeline-overlay">
          <div className="pipeline-header">
            <div style={{display: 'flex', alignItems: 'center', gap: '1rem'}}>
              <div style={{padding: '0.5rem', background: '#18181b', borderRadius: '6px', border: '1px solid #27272a'}}>📄</div>
              <div>
                <div style={{fontWeight: 500, color: '#fff'}}>{file?.name}</div>
                <div style={{fontSize: '0.75rem', color: 'var(--text-muted)'}}>{isIngestFinished ? 'Processing Pipeline Completed' : 'Processing Pipeline...'}</div>
              </div>
            </div>
            <div style={{display: 'flex', alignItems: 'center', gap: '0.5rem'}}>
              <button 
                className="btn" 
                onClick={() => setShowLogs(!showLogs)} 
                title={showLogs ? "收起日志" : "展示日志"}
                style={{ border: 'none', padding: '0.5rem', backgroundColor: showLogs ? 'var(--border-color)' : 'transparent' }}
              >
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><polyline points="4 17 10 11 4 5"></polyline><line x1="12" y1="19" x2="20" y2="19"></line></svg>
              </button>
              <button className="btn" onClick={() => setShowPipeline(false)} style={{border: 'none', fontSize: '1.2rem', padding: '0 0.5rem'}}>✕</button>
            </div>
          </div>

          <div className="pipeline-tabs">
            {PIPELINE_TABS.map(tab => (
              <div key={tab} 
                   className={`pipeline-tab ${activePipelineTab === tab ? 'active' : ''}`}
                   onClick={() => setActivePipelineTab(tab)}
                   style={{cursor: 'pointer'}}
              >
                {tab}
              </div>
            ))}
          </div>

          <div className="pipeline-body">
            <div className={`pipeline-main ${activePipelineTab === '查看切片结果' ? 'full-width' : ''}`}>
               {activePipelineTab === '查看切片结果' ? (
                 isIngestFinished ? (
                   <div className="view-chunks-layout">
                    <div className="chunks-list-area">
                      <div className="chunks-header">
                        <h2 style={{fontSize: '1.25rem', marginBottom: '1rem'}}>Content Chunks</h2>
                        <div className="filter-chips">
                          {['All', 'Text', 'Image', 'Table'].map(f => (
                            <div key={f} className={`chip ${chunkFilter === f ? 'active' : ''}`} onClick={() => setChunkFilter(f)}>{f}</div>
                          ))}
                        </div>
                        <input className="search-bar" placeholder="🔍 Search chunks..." value={searchQuery} onChange={e => setSearchQuery(e.target.value)} />
                      </div>
                      <div className="chunks-scroll-area">
                        {filteredChunks.map(c => (
                          <div key={c.id} className={`chunk-card ${selectedChunk?.id === c.id ? 'selected' : ''}`} onClick={() => setSelectedChunk(c)}>
                            <div className="chunk-meta">
                              <span className={`chunk-type-badge ${c.type}`}>{c.type}</span>
                              <span style={{fontSize: '0.7rem', color: 'var(--text-muted)'}}>{c.char_count} chars</span>
                            </div>
                            <div className="chunk-snippet">{c.raw_text}</div>
                          </div>
                        ))}
                      </div>
                    </div>
                    <div className="inspector-area">
                       <div className="inspector-header">
                          <div style={{display: 'flex', gap: '0.5rem', alignItems: 'center'}}>
                            <span className={`chunk-type-badge ${selectedChunk?.type}`}>{selectedChunk?.type}</span>
                            <span style={{fontSize: '0.875rem', opacity: 0.7}}>Detail Inspector</span>
                          </div>
                       </div>
                       <div className="inspector-content">
                          {selectedChunk ? (
                             <>
                               {selectedChunk.type === 'text' && <div style={{whiteSpace: 'pre-wrap'}}>{selectedChunk.content}</div>}
                               {selectedChunk.type === 'table' && (
                                  <div className="table-preview">
                                    <div dangerouslySetInnerHTML={{ __html: selectedChunk.tables[0] }} style={{overflow: 'auto', maxWidth: '100%', padding: '1rem', border: '1px solid #27272a', borderRadius: '8px', background: '#000'}} />
                                    <h4 style={{marginTop: '2rem', marginBottom: '1rem', fontSize: '1rem', color: 'var(--accent)'}}>AI 增强摘要</h4>
                                    <div style={{whiteSpace: 'pre-wrap', opacity: 0.8}}>{selectedChunk.content}</div>
                                  </div>
                               )}
                               {selectedChunk.type === 'image' && (
                                  <div className="image-preview">
                                    <img src={`data:image/jpeg;base64,${selectedChunk.images[0]}`} style={{maxWidth: '100%', borderRadius: '12px', border: '4px solid #18181b'}} />
                                    <h4 style={{marginTop: '2rem', marginBottom: '1rem', fontSize: '1rem', color: 'var(--accent)'}}>AI 视觉语义分析</h4>
                                    <div style={{whiteSpace: 'pre-wrap', opacity: 0.8}}>{selectedChunk.content}</div>
                                  </div>
                               )}
                             </>
                          ) : (
                             <div style={{textAlign: 'center', marginTop: '4rem', color: 'var(--text-muted)'}}>
                               <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1" strokeLinecap="round" strokeLinejoin="round" style={{marginBottom: '1rem', opacity: 0.3}}><rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect><line x1="12" y1="8" x2="12" y2="16"></line><line x1="8" y1="12" x2="16" y2="12"></line></svg>
                               <p>Select a chunk to inspect details</p>
                             </div>
                          )}
                       </div>
                    </div>
                 </div>
               ) : (
                 <div style={{padding: '2rem', textAlign: 'center', color: 'var(--text-muted)', marginTop: '4rem'}} className="pulsing">
                    <svg width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1" strokeLinecap="round" strokeLinejoin="round" style={{color: 'var(--accent)', marginBottom: '2rem'}}><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"></path><line x1="12" y1="11" x2="12" y2="17"></line><line x1="9" y1="14" x2="15" y2="14"></line></svg>
                    <h2 style={{color: '#fff', marginBottom: '1rem'}}>正在整理切片数据...</h2>
                    <p style={{maxWidth: '400px', margin: '0 auto', fontSize: '0.875rem', lineHeight: '1.6'}}>
                      AI 摘要已生成完毕，系统正在将增强后的内容同步至向量数据库并回传数据详情。
                      <br/><br/>
                      <span style={{color: 'var(--accent)'}}>👉 请观察右侧【实时详情审查器】中的日志，确认进度是否仍在推进。</span>
                    </p>
                 </div>
               )
             ) : (
                   <>
                    <h2 style={{fontSize: '1.25rem', color: '#fff', marginBottom: '0.5rem'}}>{activePipelineTab}</h2>
                   
                   {activePipelineTab === '文本解析 (Partitioning)' && (
                     <>
                      <p style={{color: 'var(--text-muted)', fontSize: '0.875rem', marginBottom: '2rem'}}>系统正在自动处理并提取结构化文本、图像特征以及高级表格数据</p>
                      <div className="elements-card">
                        <div className="elements-title" style={{color: 'var(--accent)'}}>📊 实时发现的元素清单 {stepStatuses.partitioning === 'processing' && <span className="pulsing">扫描中...</span>}</div>
                        <div className="elements-grid">
                          <div className="element-stat"><span className="label">文本段落 (Text)</span><span className="value">{elementsCounts.text || '-'}</span></div>
                          <div className="element-stat"><span className="label">图表片段 (Tables)</span><span className="value">{elementsCounts.tables || '-'}</span></div>
                          <div className="element-stat"><span className="label">独立图片 (Images)</span><span className="value">{elementsCounts.images || '-'}</span></div>
                          <div className="element-stat"><span className="label">层级标题 (Headers)</span><span className="value">{elementsCounts.titles || '-'}</span></div>
                        </div>
                      </div>
                      {stepStatuses.partitioning === 'success' && <div className="step-success-banner">✓ Partitioning completed successfully</div>}
                     </>
                   )}

                   {activePipelineTab === '智能分块 (Chunking)' && (
                      <div className="chunk-result-card">
                         <div style={{textAlign: 'center', color: '#10b981', fontSize: '0.875rem', fontWeight: 600}}>Chunking Results</div>
                         {stepStatuses.chunking === 'pending' || (stepStatuses.chunking === 'processing' && chunkStats.chunks_created === 0) ? (
                            <div style={{padding: '3rem', textAlign: 'center', color: 'var(--text-muted)'}} className="pulsing">
                               等待分块逻辑启动...
                            </div>
                         ) : (
                            <>
                              <div className="chunk-visualizer">
                                  <div className="viz-box">
                                    <span className="num">{chunkStats.atomic_elements || '-'}</span>
                                    <span className="lbl">atomic elements</span>
                                  </div>
                                  <div className="viz-arrow">➔</div>
                                  <div className="viz-box green">
                                    <span className="num">{chunkStats.chunks_created || '-'}</span>
                                    <span className="lbl">chunks created</span>
                                  </div>
                              </div>
                              <div style={{backgroundColor: 'rgba(0,0,0,0.3)', padding: '1rem', borderRadius: '8px', display: 'flex', justifyContent: 'space-between', fontSize: '0.875rem'}}>
                                  <span style={{color: 'var(--text-muted)'}}>Average chunk size</span>
                                  <span style={{fontWeight: 600}}>{chunkStats.avg_size} characters</span>
                              </div>
                            </>
                         )}
                         {stepStatuses.chunking === 'success' && (
                            <div style={{textAlign: 'center', color: '#10b981', fontSize: '0.75rem', marginTop: '1.5rem', opacity: 0.8}}>
                               {chunkStats.atomic_elements} atomic elements have been chunked by title to produce {chunkStats.chunks_created} chunks
                               <div className="step-success-banner" style={{marginTop:'1rem'}}>✓ Chunking completed successfully</div>
                            </div>
                         )}
                      </div>
                   )}

                   {activePipelineTab === 'AI摘要提取 (Summarisation)' && (
                      <div className="progress-card">
                         <div style={{color: '#a855f7', fontWeight: 600, fontSize: '0.875rem'}}>AI Summarising Progress</div>
                         {stepStatuses.summarising === 'pending' ? (
                            <div style={{padding: '3rem', textAlign: 'center', color: 'var(--text-muted)'}} className="pulsing">
                               等待 AI 摘要模型初始化...
                            </div>
                         ) : (
                            <>
                              <div className="progress-big-number">
                                 {summaryProgress.current}<span>/ {summaryProgress.total}</span>
                              </div>
                              <div style={{color: 'var(--text-muted)', fontSize: '0.875rem'}}>chunks processed</div>
                              <p style={{marginTop: '2rem', fontSize: '0.75rem', opacity: 0.6}}>Processing chunks and creating AI summaries for images and tables</p>
                              {stepStatuses.summarising === 'success' && <div className="step-success-banner" style={{marginTop:'2rem'}}>✓ AI Summarisation completed successfully</div>}
                            </>
                         )}
                      </div>
                   )}

                   {activePipelineTab === '向量化与存储' && (
                      <div className="success-checkpoint">
                         {stepStatuses.vector_store === 'success' ? (
                            <>
                               <div className="checkmark-icon">✓</div>
                               <h2 style={{fontSize: '1.5rem', marginBottom: '0.5rem'}}>Vectorization & Storage</h2>
                               <p style={{color: 'var(--text-muted)', marginBottom: '3rem'}}>Generating embeddings and storing in vector database</p>
                               <div className="step-success-banner">✓ Step completed successfully</div>
                            </>
                         ) : (
                            <div style={{padding: '3rem', textAlign: 'center', color: 'var(--text-muted)'}} className="pulsing">
                               <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" style={{color: 'var(--accent)', marginBottom: '1rem'}}><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline></svg>
                               <p>{stepStatuses.vector_store === 'processing' ? '正在连接向量数据库并同步索引...' : '等待向量化任务启动...'}</p>
                            </div>
                         )}
                      </div>
                   )}
                 </>
               )}
            </div>
            
            <div className={`pipeline-inspector ${!showLogs ? 'collapsed' : ''}`}>
                 <div className="inspector-header">实时详情审查器</div>
                 {logs.length === 0 && !isIngestFinished ? (
                   <div style={{flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', padding: '2rem', textAlign: 'center', color: 'var(--text-muted)'}}>
                      <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" style={{marginBottom: '1rem', opacity: 0.5}}><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"></path><circle cx="12" cy="12" r="3"></circle></svg>
                      <p style={{fontSize: '0.875rem'}}>正在准备解析引擎，终端日志将在此展示</p>
                   </div>
                 ) : (
                   <div style={{flex: 1, overflowY: 'auto', backgroundColor: '#000', color: '#00ff00', padding: '1rem', fontFamily: 'monospace', fontSize: '0.75rem', display: 'flex', flexDirection: 'column', gap: '0.25rem'}}>
                      <div style={{color: 'var(--text-muted)', marginBottom: '0.5rem'}}>--- 终端执行日志 ---</div>
                      {logs.map((log, i) => (
                        <div key={i} style={{wordBreak: 'break-all'}}>&gt; {log}</div>
                      ))}
                      {!isIngestFinished && <div className="pulsing" style={{marginTop: '0.5rem'}}>&gt; _</div>}
                      <div ref={logEndRef} />
                   </div>
                 )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
