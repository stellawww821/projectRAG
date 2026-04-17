import express from 'express';
import cors from 'cors';
import multer from 'multer';
import { spawn } from 'child_process';
import path from 'path';
import fs from 'fs';
import { fileURLToPath } from 'url';

const app = express();
const port = 3001;

// 兼容 ESM 下 __dirname 缺失问题（Bun 必须手动处理）
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Allow CORS from frontend
app.use(cors());
app.use(express.json());

// Set up Multer for file uploads
const uploadFolder = path.resolve(__dirname, '../../uploads');
if (!fs.existsSync(uploadFolder)) {
  fs.mkdirSync(uploadFolder, { recursive: true });
}

const storage = multer.diskStorage({
  destination: (req, file, cb) => {
    cb(null, uploadFolder);
  },
  filename: (req, file, cb) => {
    cb(null, `${Date.now()}-${file.originalname}`);
  }
});
const upload = multer({ storage });

// Python 脚本路径（相对于 projectRAG 根目录）
const PYTHON_CWD = path.resolve(__dirname, '../../');
const PYTHON_SCRIPT_PATH = path.resolve(PYTHON_CWD, 'run_pipeline_api.py');
const PYTHON_EXEC = path.resolve(PYTHON_CWD, 'venv', 'Scripts', 'python.exe');

console.log('[配置] PYTHON_CWD:', PYTHON_CWD);
console.log('[配置] PYTHON_SCRIPT_PATH:', PYTHON_SCRIPT_PATH);
console.log('[配置] PYTHON_EXEC:', PYTHON_EXEC);
console.log('[配置] uploads folder:', uploadFolder);

// 上传并通过 SSE 实时推送进度
app.post('/api/ingest', upload.single('document'), (req, res) => {
  if (!req.file) {
    return res.status(400).json({ error: 'No file uploaded' });
  }

  const filePath = req.file.path;
  console.log('[ingest] 收到文件:', filePath);

  // 设置 SSE 响应头
  res.writeHead(200, {
    'Content-Type': 'text/event-stream',
    'Cache-Control': 'no-cache',
    'Connection': 'keep-alive'
  });

  res.write(`data: ${JSON.stringify({ step: 'init', status: 'started', msg: '文件已上传，正在启动 Python 引擎...' })}\n\n`);

  const pyProcess = spawn(PYTHON_EXEC, [PYTHON_SCRIPT_PATH, 'ingest', filePath], {
    cwd: PYTHON_CWD,
    env: { ...process.env, PYTHONUNBUFFERED: '1' }
  });

  console.log('[ingest] Python 进程已启动，PID:', pyProcess.pid);

  let buffer = '';

  pyProcess.stdout.on('data', (data) => {
    const chunk = data.toString();
    buffer += chunk;

    const lines = buffer.split('\n');
    buffer = lines.pop() || '';

    for (const line of lines) {
      if (line.includes('[SYS-PROGRESS]')) {
        try {
          const jsonStr = line.split('[SYS-PROGRESS]')[1].trim();
          res.write(`data: ${jsonStr}\n\n`);
        } catch (e) {
          console.error('解析 SYS-PROGRESS 失败:', line);
        }
      } else if (line.trim().length > 0) {
        res.write(`data: ${JSON.stringify({ step: 'log', status: 'info', msg: line.trim() })}\n\n`);
      }
    }
  });

  pyProcess.stderr.on('data', (data) => {
    const errorMsg = data.toString().trim();
    if (errorMsg) {
      console.error('[Python stderr]', errorMsg);
      res.write(`data: ${JSON.stringify({ step: 'error_log', status: 'error', error: errorMsg })}\n\n`);
    }
  });

  pyProcess.on('close', (code) => {
    console.log('[ingest] Python 进程退出，code:', code);
    const finalStatus = code === 0 ? 'success' : 'error';
    res.write(`data: ${JSON.stringify({ step: 'process_exit', status: finalStatus, code })}\n\n`);
    res.end();
  });

  pyProcess.on('error', (err) => {
    console.error('[ingest] 无法启动 Python 进程:', err.message);
    res.write(`data: ${JSON.stringify({ step: 'error_log', status: 'error', error: `无法启动 Python: ${err.message}` })}\n\n`);
    res.end();
  });
});

app.post('/api/chat', (req, res) => {
  const { query } = req.body;
  if (!query) {
    return res.status(400).json({ error: 'Query is required' });
  }

  res.writeHead(200, {
    'Content-Type': 'text/event-stream',
    'Cache-Control': 'no-cache',
    'Connection': 'keep-alive'
  });

  const pyProcess = spawn(PYTHON_EXEC, [PYTHON_SCRIPT_PATH, 'chat', query], {
    cwd: PYTHON_CWD,
    env: { ...process.env, PYTHONUNBUFFERED: '1' }
  });

  let buffer = '';

  pyProcess.stdout.on('data', (data) => {
    const chunk = data.toString();
    buffer += chunk;

    const lines = buffer.split('\n');
    buffer = lines.pop() || '';

    for (const line of lines) {
      if (line.includes('[SYS-PROGRESS]')) {
        try {
          const jsonStr = line.split('[SYS-PROGRESS]')[1].trim();
          res.write(`data: ${jsonStr}\n\n`);
        } catch (e) { /* ignore */ }
      }
    }
  });

  pyProcess.stderr.on('data', (data) => {
    // stderr 通常是 Python 的 WARNING，忽略即可
  });

  pyProcess.on('close', () => {
    res.end();
  });
});

app.listen(port, () => {
  console.log(`[后端服务] 运行在 http://localhost:${port}`);
});
