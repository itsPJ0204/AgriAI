import { create } from 'zustand';
import { persist } from 'zustand/middleware';

export interface ScanResult {
  id: string;
  date: string;
  type: 'Field Analysis' | 'Disease Scan' | 'Fertilizer Plan';
  summary: string;
  healthScore?: number; // Represented as 0-100 for trending
}

interface AppState {
  recentScans: ScanResult[];
  addScan: (scan: Omit<ScanResult, 'id' | 'date'>) => void;
  clearHistory: () => void;
}

export const useStore = create<AppState>()(
  persist(
    (set) => ({
      recentScans: [],
      addScan: (scan) => set((state) => ({
        recentScans: [
          {
            ...scan,
            id: crypto.randomUUID(),
            date: new Date().toISOString(),
          },
          ...state.recentScans
        ].slice(0, 50) 
      })),
      clearHistory: () => set({ recentScans: [] }),
    }),
    {
      name: 'agriai-storage', 
    }
  )
);
