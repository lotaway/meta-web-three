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

export const useReporting = () => {
  const { t } = useI18n()
  const activeTab = ref('balance')
  const balanceSubTab = ref('assets')
  const incomeSubTab = ref('revenue')
  const balanceDate = ref('')
  const balanceLoading = ref(false)
  const balanceSheet = ref<BalanceSheetReport | null>(null)
  const incomeStartDate = ref('')
  const incomeEndDate = ref('')
  const incomeLoading = ref(false)
  const incomeStatement = ref<IncomeStatementReport | null>(null)
  const trialDate = ref('')
  const trialLoading = ref(false)
  const trialBalance = ref<TrialBalanceReport | null>(null)
  const reportRequestIds = new WeakMap<Ref<boolean>, number>()

  const formatNumber = (num: number | undefined | null): string => {
    if (num === undefined || num === null) return '0.00'
    return new Intl.NumberFormat(getLocale(), {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    }).format(num)
  }

  const handleTabChange = (tabName: string) => {
    if (tabName === 'balance' && balanceSheet.value) balanceSubTab.value = 'assets'
    if (tabName === 'income' && incomeStatement.value) incomeSubTab.value = 'revenue'
  }

  const loadReport = async <T>(
    valid: boolean,
    loading: Ref<boolean>,
    request: ReportRequest<T>,
    assign: (data: T) => void,
    invalidMessage: string,
    errorMessage: string,
  ) => {
    if (!valid) {
      ElMessage.warning(invalidMessage)
      return
    }
    const requestId = (reportRequestIds.get(loading) ?? 0) + 1
    reportRequestIds.set(loading, requestId)
    loading.value = true
    try {
      const response = await request()
      if (reportRequestIds.get(loading) !== requestId) return
      if (response.code === 0 || response.code === '0000') assign(response.data)
      else ElMessage.error(response.message || t('reporting.queryFailed'))
    } catch (error: unknown) {
      if (reportRequestIds.get(loading) === requestId) {
        console.error('Failed to load financial report:', error)
        ElMessage.error(errorMessage)
      }
    } finally {
      if (reportRequestIds.get(loading) === requestId) loading.value = false
    }
  }

  const loadBalanceSheet = () => loadReport(
    Boolean(balanceDate.value),
    balanceLoading,
    () => getBalanceSheet(balanceDate.value),
    data => { balanceSheet.value = data },
    t('reporting.selectReportDate'),
    t('reporting.balanceSheetFailed'),
  )

  const loadIncomeStatement = () => loadReport(
    Boolean(incomeStartDate.value && incomeEndDate.value),
    incomeLoading,
    () => getIncomeStatement(incomeStartDate.value, incomeEndDate.value),
    data => { incomeStatement.value = data },
    t('reporting.selectDateRange'),
    t('reporting.profitSheetFailed'),
  )

  const loadTrialBalance = () => loadReport(
    Boolean(trialDate.value),
    trialLoading,
    () => getTrialBalance(trialDate.value),
    data => { trialBalance.value = data },
    t('reporting.selectReportDate'),
    t('reporting.trialBalanceFailed'),
  )

  const downloadBlob = (blob: Blob, fileName: string) => {
    const url = window.URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = fileName
    link.click()
    window.URL.revokeObjectURL(url)
  }

  const exportReport = async (
    valid: boolean,
    request: () => Promise<Blob>,
    fileName: string,
    invalidMessage: string,
  ) => {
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

  const handleExportBalanceSheet = () => exportReport(
    Boolean(balanceDate.value),
    () => exportBalanceSheet(balanceDate.value),
    `${t('reporting.balanceSheetFileName')}_${balanceDate.value}.csv`,
    t('reporting.selectReportDate'),
  )

  const handleExportIncomeStatement = () => exportReport(
    Boolean(incomeStartDate.value && incomeEndDate.value),
    () => exportIncomeStatement(incomeStartDate.value, incomeEndDate.value),
    `${t('reporting.incomeStatementFileName')}_${incomeStartDate.value}_${incomeEndDate.value}.xlsx`,
    t('reporting.selectDateRange'),
  )

  const handleExportTrialBalance = () => exportReport(
    Boolean(trialDate.value),
    () => exportTrialBalance(trialDate.value),
    `${t('reporting.trialBalanceFileName')}_${trialDate.value}.xlsx`,
    t('reporting.selectReportDate'),
  )

  return {
    t,
    activeTab,
    balanceSubTab,
    incomeSubTab,
    balanceDate,
    balanceLoading,
    balanceSheet,
    incomeStartDate,
    incomeEndDate,
    incomeLoading,
    incomeStatement,
    trialDate,
    trialLoading,
    trialBalance,
    formatNumber,
    handleTabChange,
    loadBalanceSheet,
    loadIncomeStatement,
    loadTrialBalance,
    handleExportBalanceSheet,
    handleExportIncomeStatement,
    handleExportTrialBalance,
  }
}
