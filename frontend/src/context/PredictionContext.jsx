import { useState, createContext, useContext } from 'react'

const PredictionContext = createContext()

export function PredictionProvider({ children }) {
  const [history, setHistory] = useState([])
  const [currentPrediction, setCurrentPrediction] = useState(null)

  const addPrediction = (prediction) => {
    setHistory(prev => [{ ...prediction, id: Date.now(), timestamp: new Date() }, ...prev].slice(0, 20))
    setCurrentPrediction(prediction)
  }

  const clearHistory = () => setHistory([])

  return (
    <PredictionContext.Provider value={{ history, currentPrediction, addPrediction, clearHistory, setCurrentPrediction }}>
      {children}
    </PredictionContext.Provider>
  )
}

export const usePrediction = () => useContext(PredictionContext)
