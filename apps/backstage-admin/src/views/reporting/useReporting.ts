import { ref, type Ref } from 'vue'
import { ElMessage } from 'element-plus'
import {
  getBalanceSheet,
  getIncomeStatement,
  getTrialBalance,
  exportBalanceSheet,
  exportIncomeStatement,
  exportTrialBalance,
  type BalanceSheetReport,
  type IncomeStatementReport,
  type TrialBalanceReport,
} from '@/apis/reporting'
import { useI18n } from 'vue-i18n'
import { getLocale } from '@/locales'
import type { CommonResult } from '@/types/common'

type ReportRequest<T> = () => Promise<CommonResult<T>>
type Translate = (key: string) => string

const reportRequestIds = new WeakMap<Ref<boolean>, number>()

function createReportingState() {
  return {
    activeTab: ref('balance'),
    balanceSubTab: ref('assets'),
    incomeSubTab: ref('revenue'),
    balanceDate: ref(''),
    balanceLoading: ref(false),
    balanceSheet: ref<BalanceSheetReport | null>(null),
    incomeStartDate: ref(''),
    incomeEndDate: ref(''),
    incomeLoading: ref(false),
    incomeStatement: ref<IncomeStatementReport | null>(null),
    trialDate: ref(''),
    trialLoading: ref(false),
    trialBalance: ref<TrialBalanceReport | null>(null),
  }
}

type ReportingState = ReturnType<typeof createReportingState>

function formatReportNumber(num: number | undefined | null): string {
  if (num === undefined || num === null) return '0.00'
  return new Intl.NumberFormat(getLocale(), {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }).format(num)
}

function applyTabChange(state: ReportingState, tabName: string) {
  if (tabName === 'balance' && state.balanceSheet.value) state.balanceSubTab.value = 'assets'
  if (tabName === 'income' && state.incomeStatement.value) state.incomeSubTab.value = 'revenue'
}

function reportReportError(error: unknown, message: string) {
  console.error('Failed to load financial report:', error)
  ElMessage.error(message)
}

async function loadReport<T>(
  valid: boolean, loading: Ref<boolean>, request: ReportRequest<T>, assign: (data: T) => void,
  messages: { invalid: string; error: string }, t: Translate,
) {
  if (!valid) return ElMessage.warning(messages.invalid)
  const requestId = (reportRequestIds.get(loading) ?? 0) + 1
  reportRequestIds.set(loading, requestId)
  loading.value = true
  try {
    const response = await request()
    if (reportRequestIds.get(loading) !== requestId) return
    if (response.code === 0 || response.code === '0000') assign(response.data)
    else ElMessage.error(response.message || t('reporting.queryFailed'))
  } catch (error: unknown) {
    if (reportRequestIds.get(loading) === requestId) reportReportError(error, messages.error)
  } finally {
    if (reportRequestIds.get(loading) === requestId) loading.value = false
  }
}

function createReportingLoaders(state: ReportingState, t: Translate) {
  const loadBalanceSheet = () => loadReport(Boolean(state.balanceDate.value), state.balanceLoading, () => getBalanceSheet(state.balanceDate.value), data => { state.balanceSheet.value = data }, { invalid: t('reporting.selectReportDate'), error: t('reporting.balanceSheetFailed') }, t)
  const loadIncomeStatement = () => loadReport(Boolean(state.incomeStartDate.value && state.incomeEndDate.value), state.incomeLoading, () => getIncomeStatement(state.incomeStartDate.value, state.incomeEndDate.value), data => { state.incomeStatement.value = data }, { invalid: t('reporting.selectDateRange'), error: t('reporting.profitSheetFailed') }, t)
  const loadTrialBalance = () => loadReport(Boolean(state.trialDate.value), state.trialLoading, () => getTrialBalance(state.trialDate.value), data => { state.trialBalance.value = data }, { invalid: t('reporting.selectReportDate'), error: t('reporting.trialBalanceFailed') }, t)
  return { loadBalanceSheet, loadIncomeStatement, loadTrialBalance }
}

function downloadBlob(blob: Blob, fileName: string) {
  const url = window.URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = fileName
  link.click()
  window.URL.revokeObjectURL(url)
}

async function exportReport(
  valid: boolean, request: () => Promise<Blob>, fileName: string,
  invalidMessage: string, t: Translate,
) {
  if (!valid) {
    ElMessage.warning(invalidMessage)
    return
  }
  try {
    downloadBlob(await request(), fileName)
    ElMessage.success(t('reporting.exportSuccess'))
  } catch (error: unknown) {
    console.error('Failed to export financial report:', error)
    ElMessage.error(t('reporting.exportFailed'))
  }
}

function createReportingExporters(state: ReportingState, t: Translate) {
  const handleExportBalanceSheet = () => exportReport(Boolean(state.balanceDate.value), () => exportBalanceSheet(state.balanceDate.value), `${t('reporting.balanceSheetFileName')}_${state.balanceDate.value}.csv`, t('reporting.selectReportDate'), t)
  const handleExportIncomeStatement = () => exportReport(Boolean(state.incomeStartDate.value && state.incomeEndDate.value), () => exportIncomeStatement(state.incomeStartDate.value, state.incomeEndDate.value), `${t('reporting.incomeStatementFileName')}_${state.incomeStartDate.value}_${state.incomeEndDate.value}.xlsx`, t('reporting.selectDateRange'), t)
  const handleExportTrialBalance = () => exportReport(Boolean(state.trialDate.value), () => exportTrialBalance(state.trialDate.value), `${t('reporting.trialBalanceFileName')}_${state.trialDate.value}.xlsx`, t('reporting.selectReportDate'), t)
  return { handleExportBalanceSheet, handleExportIncomeStatement, handleExportTrialBalance }
}

export const useReporting = () => {
  const { t } = useI18n()
  const state = createReportingState()
  return {
    t,
    ...state,
    ...createReportingLoaders(state, t),
    ...createReportingExporters(state, t),
    formatNumber: formatReportNumber,
    handleTabChange: (tabName: string) => applyTabChange(state, tabName),
  }
}
