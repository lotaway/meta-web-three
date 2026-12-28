import http, { downloadBlob } from '@/utils/http'
import type { CommonResult } from '@/types/common'

export interface AccountBalanceItem {
  id: number
  accountNo: string
  accountName: string
  type: 'CASH' | 'BANK' | 'VIRTUAL' | 'CREDIT'
  balance: number
  status: 'ACTIVE' | 'FROZEN' | 'CLOSED'
  createdAt: string
  updatedAt: string
}

export interface AccountSubjectItem {
  id: number
  subjectCode: string
  subjectName: string
  direction: 'DEBIT' | 'CREDIT'
  parentId: number | null
  level: number
  status: 'ACTIVE' | 'DISABLED'
  balance: number
  createdAt: string
  updatedAt: string
}

export interface BalanceSheetReport {
  reportDate: string
  totalAssets: number
  totalLiabilities: number
  totalEquity: number
  assets: AccountBalanceItem[]
  liabilities: AccountBalanceItem[]
}

export interface IncomeStatementReport {
  startDate: string
  endDate: string
  totalRevenue: number
  totalExpenses: number
  netProfit: number
  revenueSubjects: AccountSubjectItem[]
  expenseSubjects: AccountSubjectItem[]
}

export interface TrialBalanceReport {
  reportDate: string
  totalDebit: number
  totalCredit: number
  isBalanced: boolean
  subjects: AccountSubjectItem[]
}

export const getBalanceSheet = (asOfDate: string) => {
  return http<BalanceSheetReport>({
    url: '/api/finance/reports/balance-sheet',
    method: 'get',
    params: { asOfDate }
  })
}

export const getIncomeStatement = (startDate: string, endDate: string) => {
  return http<IncomeStatementReport>({
    url: '/api/finance/reports/income-statement',
    method: 'get',
    params: { startDate, endDate }
  })
}

export const getTrialBalance = (asOfDate: string) => {
  return http<TrialBalanceReport>({
    url: '/api/finance/reports/trial-balance',
    method: 'get',
    params: { asOfDate }
  })
}

export const exportBalanceSheet = (asOfDate: string) => {
  return downloadBlob({
    url: '/api/finance/reports/balance-sheet/export',
    method: 'get',
    params: { asOfDate },
    responseType: 'blob'
  })
}

export const exportIncomeStatement = (startDate: string, endDate: string) => {
  return downloadBlob({
    url: '/api/finance/reports/income-statement/export',
    method: 'get',
    params: { startDate, endDate },
    responseType: 'blob'
  })
}

export const exportTrialBalance = (asOfDate: string) => {
  return downloadBlob({
    url: '/api/finance/reports/trial-balance/export',
    method: 'get',
    params: { asOfDate },
    responseType: 'blob'
  })
}
