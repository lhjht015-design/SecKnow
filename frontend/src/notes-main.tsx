import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import ClassNotes from './notes'

createRoot(document.getElementById('root')!).render(<StrictMode><ClassNotes /></StrictMode>)
