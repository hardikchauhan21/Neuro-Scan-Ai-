import { createContext, useContext, useEffect, useState } from 'react'
import { getModelInfo } from '../api'

const ModelInfoContext = createContext()

// Measured results come from the server's evaluation report, so no page types in its own.
export function ModelInfoProvider({ children }) {
  const [state, setState] = useState({ status: 'loading', info: null })

  useEffect(() => {
    getModelInfo()
      .then((info) => setState({ status: 'online', info }))
      .catch(() => setState({ status: 'offline', info: null }))
  }, [])

  return (
    <ModelInfoContext.Provider value={{ ...state, evaluation: state.info?.evaluation }}>
      {children}
    </ModelInfoContext.Provider>
  )
}

export const useModelInfo = () => useContext(ModelInfoContext)
