import { ref } from 'vue'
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
  type TrialBalanceReport
} from '@/apis/reporting'
import { useI18n } from 'vue-i18n'
import { getLocale } from '@/locales'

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

const formatNumber = (num: number | undefined | null): string => {
  if (num === undefined || num === null) return '0.00'
  return new Intl.NumberFormat(getLocale(), {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2
  }).format(num)
}

const handleTabChange = (tabName: string) => {
  if (tabName === 'balance' && balanceSheet.value) {
    balanceSubTab.value = 'assets'
  } else if (tabName === 'income' && incomeStatement.value) {
    incomeSubTab.value = 'revenue'
  }
}

const loadBalanceSheet = async () => {
  if (!balanceDate.value) {
    ElMessage.warning(t('reporting.selectReportDate'))
    return
  }
  balanceLoading.value = true
  try {
    const res = await getBalanceSheet(balanceDate.value)
    if (res.data.code === 0) {
      balanceSheet.value = res.data.data
    } else {
      ElMessage.error(res.data.message || t('reporting.queryFailed'))
    }
  } catch (error) {
    ElMessage.error(t('reporting.balanceSheetFailed'))
  } finally {
    balanceLoading.value = false
  }
}

const loadIncomeStatement = async () => {
  if (!incomeStartDate.value || !incomeEndDate.value) {
    ElMessage.warning(t('reporting.selectDateRange'))
    return
  }
  incomeLoading.value = true
  try {
    const res = await getIncomeStatement(incomeStartDate.value, incomeEndDate.value)
    if (res.data.code === 0) {
      incomeStatement.value = res.data.data
    } else {
      ElMessage.error(res.data.message || t('reporting.queryFailed'))
    }
  } catch (error) {
    ElMessage.error(t('reporting.profitSheetFailed'))
  } finally {
    incomeLoading.value = false
  }
}

const loadTrialBalance = async () => {
  if (!trialDate.value) {
    ElMessage.warning(t('reporting.selectReportDate'))
    return
  }
  trialLoading.value = true
  try {
    const res = await getTrialBalance(trialDate.value)
    if (res.data.code === 0) {
      trialBalance.value = res.data.data
    } else {
      ElMessage.error(res.data.message || t('reporting.queryFailed'))
    }
  } catch (error) {
    ElMessage.error(t('reporting.trialBalanceFailed'))
  } finally {
    trialLoading.value = false
  }
}

const handleExportBalanceSheet = async () => {
  if (!balanceDate.value) {
    ElMessage.warning(t('reporting.selectReportDate'))
    return
  }
  try {
    const blob = await exportBalanceSheet(balanceDate.value)
    const url = window.URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `${t('reporting.balanceSheetFileName')}_${balanceDate.value}.xlsx`
    link.click()
    window.URL.revokeObjectURL(url)
    ElMessage.success(t('reporting.exportSuccess'))
  } catch (error) {
    ElMessage.error(t('reporting.exportFailed'))
  }
}

const handleExportIncomeStatement = async () => {
  if (!incomeStartDate.value || !incomeEndDate.value) {
    ElMessage.warning(t('reporting.selectDateRange'))
    return
  }
  try {
    const blob = await exportIncomeStatement(incomeStartDate.value, incomeEndDate.value)
    const url = window.URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `${t('reporting.incomeStatementFileName')}_${incomeStartDate.value}_${incomeEndDate.value}.xlsx`
    link.click()
    window.URL.revokeObjectURL(url)
    ElMessage.success(t('reporting.exportSuccess'))
  } catch (error) {
    ElMessage.error(t('reporting.exportFailed'))
  }
}

const handleExportTrialBalance = async () => {
  if (!trialDate.value) {
    ElMessage.warning(t('reporting.selectReportDate'))
    return
  }
  try {
    const blob = await exportTrialBalance(trialDate.value)
    const url = window.URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `${t('reporting.trialBalanceFileName')}_${trialDate.value}.xlsx`
    link.click()
    window.URL.revokeObjectURL(url)
    ElMessage.success(t('reporting.exportSuccess'))
  } catch (error) {
    ElMessage.error(t('reporting.exportFailed'))
  }
}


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
    handleExportTrialBalance
  }
}
