import {
  BookOpen,
  Bot,
  FileSearch,
  Files,
  GitCompare,
  GraduationCap,
  LayoutDashboard,
  MessageSquareText,
  Microscope,
  Settings,
} from 'lucide-react'

export const SIDEBAR_NAV_ITEMS = [
  { id: 'dashboard', label: 'Dashboard', path: '/', icon: LayoutDashboard, phase: 1 },
  { id: 'documents', label: 'My Documents', path: '/documents', icon: Files, phase: 2 },
  { id: 'chat', label: 'AI Chat', path: '/chat', icon: MessageSquareText, phase: 4 },
  { id: 'search', label: 'Smart Search', path: '/search', icon: FileSearch, phase: 4 },
  { id: 'summarizer', label: 'Summarizer', path: '/summarizer', icon: BookOpen, phase: 5 },
  { id: 'compare', label: 'Compare Documents', path: '/compare', icon: GitCompare, phase: 5 },
  { id: 'study', label: 'Study Mode', path: '/study', icon: GraduationCap, phase: 6 },
  { id: 'research', label: 'Research Intelligence', path: '/research', icon: Microscope, phase: 5 },
  { id: 'agent', label: 'Research Agent', path: '/agent', icon: Bot, phase: 6 },
  { id: 'settings', label: 'Settings', path: '/settings', icon: Settings, phase: 1 },
]
