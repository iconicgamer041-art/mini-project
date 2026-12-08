import { lazy, Suspense } from 'react'
import { Navigate, Route, Routes } from 'react-router-dom'
import Layout from './components/Layout'
const Dashboard = lazy(() => import('./pages/Dashboard'))
const LiveDetection = lazy(() => import('./pages/LiveDetection'))
const History = lazy(() => import('./pages/History'))
const Analytics = lazy(() => import('./pages/Analytics'))
const AITesting = lazy(() => import('./pages/AITesting'))
const CameraSettings = lazy(() => import('./pages/CameraSettings'))
const AISettings = lazy(() => import('./pages/AISettings'))
const PrivacySettings = lazy(() => import('./pages/PrivacySettings'))
const EvidenceGallery = lazy(() => import('./pages/EvidenceGallery'))
const ClassroomAnalytics = lazy(() => import('./pages/ClassroomAnalytics'))

export default function App() { return <Layout><Suspense fallback={<div className="page-loading">Loading workspace…</div>}><Routes><Route path="/" element={<Dashboard/>}/><Route path="/live" element={<LiveDetection/>}/><Route path="/history" element={<History/>}/><Route path="/analytics" element={<Analytics/>}/><Route path="/classroom-analytics" element={<ClassroomAnalytics/>}/><Route path="/testing" element={<AITesting/>}/><Route path="/cameras" element={<CameraSettings/>}/><Route path="/ai-settings" element={<AISettings/>}/><Route path="/privacy" element={<PrivacySettings/>}/><Route path="/evidence" element={<EvidenceGallery/>}/><Route path="*" element={<Navigate to="/" replace/>}/></Routes></Suspense></Layout> }
