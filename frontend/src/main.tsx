import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import '@fontsource/oxygen/latin-300.css'
import '@fontsource/oxygen/latin-400.css'
import '@fontsource/oxygen/latin-700.css'
import { App } from './App'
import './styles/tokens.css'
import './styles/global.css'

const rootElement = document.getElementById('root')
if (!rootElement) throw new Error('Helios could not find the #root mount element.')

createRoot(rootElement).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
