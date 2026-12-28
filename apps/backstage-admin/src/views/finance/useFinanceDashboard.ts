import { ref, onBeforeUnmount, onMounted } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import type { TagType } from '@/types/ui'
import {
  listSubjectsAPI,
  createSubjectAPI,
  disableSubjectAPI,
  enableSubjectAPI,
  type AccountSubject,
  listAccountsAPI,
  createAccountAPI,
  freezeAccountAPI,
  unfreezeAccountAPI,
  closeAccountAPI,
  type Account,
  listVouchersAPI,
  createVoucherAPI,
  submitVoucherAPI,
  approveVoucherAPI,
  postVoucherAPI,
  type Voucher,
  listArAPI,
  createArAPI,
  getOverdueArAPI,
  listApAPI,
  createApAPI,
  getOverdueApAPI,
  type ArApRecord,
  type CostCenter,
  type StandardCost,
  type CostVariance,
  type FinancialRatio,
  listCostCentersAPI,
  listStandardCostsAPI,
  listCostVariancesAPI,
  listRatiosAPI
} from '@/apis/finance'
import { listCashPlansAPI } from '@/apis/cash'
import { listBudgetsAPI } from '@/apis/budget'
import { useI18n } from 'vue-i18n'

export const useFinanceDashboard = () => {
const { t } = useI18n()
interface FinanceDashboardData {
  accounts: number
  vouchers: number
  cashPlans: number
  budgets: number
  overdueAr: number
  overdueAp: number
}

const activeTab = ref('dashboard')
const loading = ref(false)
let disposed = false
const requestIds = {
  dashboard: 0,
  subjects: 0,
  accounts: 0,
  vouchers: 0,
  arAp: 0,
  cost: 0,
  ratios: 0,
}
const dashData = ref<FinanceDashboardData>({
  accounts: 0,
  vouchers: 0,
  cashPlans: 0,
  budgets: 0,
  overdueAr: 0,
  overdueAp: 0
})

const subjects = ref<AccountSubject[]>([])
const accounts = ref<Account[]>([])
const vouchers = ref<Voucher[]>([])
const arRecords = ref<ArApRecord[]>([])
const apRecords = ref<ArApRecord[]>([])
const costCenters = ref<CostCenter[]>([])
const standardCosts = ref<StandardCost[]>([])
const costVariances = ref<CostVariance[]>([])
const ratios = ref<FinancialRatio[]>([])

const reportLoadFailure = (results: readonly { status: 'fulfilled' | 'rejected' }[]) => {
  if (results.some(result => result.status === 'rejected')) {
    ElMessage.error(t('common.loadFailed'))
  }
}

const reportOperationFailure = (error: unknown) => {
  console.error('Finance dashboard operation failed:', error)
  ElMessage.error(t('message.operationFailed'))
}

const loadDashboard = async () => {
  if (disposed) return
  const requestId = ++requestIds.dashboard
  const results = await Promise.allSettled([
    listCashPlansAPI({}),
    listBudgetsAPI({}),
    listAccountsAPI({}),
    listVouchersAPI({})
  ])
  if (disposed || requestId !== requestIds.dashboard) return
  const [cashPlans, budgets, financeAccounts, financeVouchers] = results
  if (cashPlans.status === 'fulfilled') dashData.value.cashPlans = cashPlans.value.data?.length || 0
  if (budgets.status === 'fulfilled') dashData.value.budgets = budgets.value.data?.length || 0
  if (financeAccounts.status === 'fulfilled') dashData.value.accounts = financeAccounts.value.data?.length || 0
  if (financeVouchers.status === 'fulfilled') dashData.value.vouchers = financeVouchers.value.data?.length || 0
  reportLoadFailure(results)
}

const loadSubjects = async () => {
  if (disposed) return
  const requestId = ++requestIds.subjects
  loading.value = true
  try {
    const res = await listSubjectsAPI({})
    if (!disposed && requestId === requestIds.subjects) subjects.value = res.data || []
  } catch (error: unknown) {
    if (!disposed && requestId === requestIds.subjects) {
      console.error('Failed to load account subjects:', error)
      ElMessage.error(t('common.loadFailed'))
    }
  } finally {
    if (!disposed && requestId === requestIds.subjects) loading.value = false
  }
}

const subjectDialog = ref(false)
const subjectForm = ref({ subjectCode: '', subjectName: '', subjectType: 'ASSET', level: 1, balanceDirection: 'DEBIT' })

const createSubject = async () => {
  try {
    await createSubjectAPI(subjectForm.value)
    ElMessage.success(t('finance.created'))
    subjectDialog.value = false
    await loadSubjects()
  } catch (error: unknown) {
    reportOperationFailure(error)
  }
}

const toggleSubject = async (id: number, enable: boolean) => {
  try {
    if (enable) await enableSubjectAPI(id)
    else await disableSubjectAPI(id)
    ElMessage.success(t('finance.updated'))
    await loadSubjects()
  } catch (error: unknown) {
    reportOperationFailure(error)
  }
}

const loadFinanceAccounts = async () => {
  if (disposed) return
  const requestId = ++requestIds.accounts
  try {
    const res = await listAccountsAPI({})
    if (!disposed && requestId === requestIds.accounts) accounts.value = res.data || []
  } catch (error: unknown) {
    if (!disposed && requestId === requestIds.accounts) {
      console.error('Failed to load finance accounts:', error)
      ElMessage.error(t('common.loadFailed'))
    }
  }
}

const accountDialog = ref(false)
const accountForm = ref({ accountCode: '', accountName: '', accountType: 'CASH', currency: 'CNY', description: '' })

const createFinanceAccount = async () => {
  try {
    await createAccountAPI(accountForm.value)
    ElMessage.success(t('finance.created'))
    accountDialog.value = false
    await loadFinanceAccounts()
  } catch (error: unknown) {
    reportOperationFailure(error)
  }
}

const runAccountAction = async (action: () => Promise<unknown>) => {
  try {
    await action()
    await loadFinanceAccounts()
  } catch (error: unknown) {
    reportOperationFailure(error)
  }
}

const freezeAccount = (id: number) => runAccountAction(() => freezeAccountAPI(id))
const unfreezeAccount = (id: number) => runAccountAction(() => unfreezeAccountAPI(id))
const closeAccount = (id: number) => runAccountAction(() => closeAccountAPI(id))

const loadVouchers = async () => {
  if (disposed) return
  const requestId = ++requestIds.vouchers
  try {
    const res = await listVouchersAPI({})
    if (!disposed && requestId === requestIds.vouchers) vouchers.value = res.data || []
  } catch (error: unknown) {
    if (!disposed && requestId === requestIds.vouchers) {
      console.error('Failed to load vouchers:', error)
      ElMessage.error(t('common.loadFailed'))
    }
  }
}

const voucherDialog = ref(false)
const voucherForm = ref({ voucherNo: '', voucherType: 'GENERAL', remark: '' })

const createVoucher = async () => {
  try {
    await createVoucherAPI(voucherForm.value)
    ElMessage.success(t('finance.created'))
    voucherDialog.value = false
    await loadVouchers()
  } catch (error: unknown) {
    reportOperationFailure(error)
  }
}

const approveV = async (id: number) => {
  try {
    const { value } = await ElMessageBox.prompt(t('finance.approverPrompt'), t('finance.approveVoucher'))
    if (!value) return
    await approveVoucherAPI(id, value)
    ElMessage.success(t('finance.approved'))
    await loadVouchers()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') reportOperationFailure(error)
  }
}

const submitV = async (id: number) => {
  try {
    await submitVoucherAPI(id)
    ElMessage.success(t('finance.submitted'))
    await loadVouchers()
  } catch (error: unknown) {
    reportOperationFailure(error)
  }
}

const postV = async (id: number) => {
  try {
    await postVoucherAPI(id)
    ElMessage.success(t('finance.posted'))
    await loadVouchers()
  } catch (error: unknown) {
    reportOperationFailure(error)
  }
}

const loadArAp = async () => {
  if (disposed) return
  const requestId = ++requestIds.arAp
  const results = await Promise.allSettled([
    listArAPI(),
    listApAPI(),
    getOverdueArAPI(),
    getOverdueApAPI()
  ])
  if (disposed || requestId !== requestIds.arAp) return
  const [ar, ap, overdueAr, overdueAp] = results
  if (ar.status === 'fulfilled') arRecords.value = ar.value.data || []
  if (ap.status === 'fulfilled') apRecords.value = ap.value.data || []
  if (overdueAr.status === 'fulfilled') dashData.value.overdueAr = overdueAr.value.data?.length || 0
  if (overdueAp.status === 'fulfilled') dashData.value.overdueAp = overdueAp.value.data?.length || 0
  reportLoadFailure(results)
}

const arDialog = ref(false)
const arForm = ref({ customerOrSupplierName: '', amount: 0, dueDate: '' })

const createAr = async () => {
  try {
    await createArAPI(arForm.value)
    ElMessage.success(t('finance.arCreated'))
    arDialog.value = false
    await loadArAp()
  } catch (error: unknown) {
    reportOperationFailure(error)
  }
}

const apDialog = ref(false)
const apForm = ref({ customerOrSupplierName: '', amount: 0, dueDate: '' })

const createAp = async () => {
  try {
    await createApAPI(apForm.value)
    ElMessage.success(t('finance.apCreated'))
    apDialog.value = false
    await loadArAp()
  } catch (error: unknown) {
    reportOperationFailure(error)
  }
}

const loadCost = async () => {
  if (disposed) return
  const requestId = ++requestIds.cost
  const results = await Promise.allSettled([
    listCostCentersAPI(),
    listStandardCostsAPI(),
    listCostVariancesAPI()
  ])
  if (disposed || requestId !== requestIds.cost) return
  const [centers, standard, variances] = results
  if (centers.status === 'fulfilled') costCenters.value = centers.value.data || []
  if (standard.status === 'fulfilled') standardCosts.value = standard.value.data || []
  if (variances.status === 'fulfilled') costVariances.value = variances.value.data || []
  reportLoadFailure(results)
}

const loadRatios = async () => {
  if (disposed) return
  const requestId = ++requestIds.ratios
  try {
    const res = await listRatiosAPI()
    if (!disposed && requestId === requestIds.ratios) ratios.value = res.data || []
  } catch (error: unknown) {
    if (!disposed && requestId === requestIds.ratios) {
      console.error('Failed to load financial ratios:', error)
      ElMessage.error(t('common.loadFailed'))
    }
  }
}

const refreshAll = () => {
  if (disposed) return
  void loadDashboard()
  void loadSubjects()
  void loadFinanceAccounts()
  void loadVouchers()
  void loadArAp()
  void loadCost()
  void loadRatios()
}

const getStatusText = (status?: string) => {
  const statuses: Record<string, string> = {
    ACTIVE: t('finance.statusActive'),
    INACTIVE: t('finance.statusInactive'),
    PENDING: t('finance.statusPending'),
    SUBMITTED: t('finance.statusSubmitted'),
    APPROVED: t('finance.statusApproved'),
    REJECTED: t('finance.statusRejected'),
    POSTED: t('finance.statusPosted'),
    CLOSED: t('finance.statusClosed'),
    DRAFT: t('finance.statusDraft'),
    OVERDUE: t('finance.statusOverdue'),
    FROZEN: t('finance.statusFrozen')
  }
  return statuses[status || ''] || status || '-'
}

const getSubjectTypeText = (type: string) => {
  const types: Record<string, string> = {
    ASSET: t('finance.asset'),
    LIABILITY: t('finance.liability'),
    EQUITY: t('finance.equity'),
    REVENUE: t('finance.revenue'),
    EXPENSE: t('finance.expense')
  }
  return types[type] || type
}

const getDirectionText = (direction: string) => direction === 'DEBIT'
  ? t('finance.debit')
  : direction === 'CREDIT'
    ? t('finance.credit')
    : direction

const getAccountTypeText = (type: string) => {
  const types: Record<string, string> = {
    CASH: t('finance.cash'),
    BANK: t('finance.bank'),
    RECEIVABLE: t('finance.receivable'),
    PAYABLE: t('finance.payable'),
    FIXED_ASSET: t('finance.fixedAsset')
  }
  return types[type] || type
}

const getVoucherTypeText = (type: string) => {
  const types: Record<string, string> = {
    GENERAL: t('finance.general'),
    PAYMENT: t('finance.payment'),
    RECEIPT: t('finance.receipt'),
    TRANSFER: t('finance.transfer')
  }
  return types[type] || type
}

const statusTag = (status?: string): TagType => {
  const statuses: Record<string, TagType> = {
    ACTIVE: 'success',
    INACTIVE: 'info',
    PENDING: 'info',
    SUBMITTED: 'warning',
    APPROVED: 'success',
    REJECTED: 'danger',
    POSTED: 'success',
    CLOSED: 'info',
    DRAFT: 'info',
    OVERDUE: 'danger'
  }
  return statuses[status || ''] || 'info'
}

onMounted(refreshAll)

onBeforeUnmount(() => {
  disposed = true
  Object.keys(requestIds).forEach(key => {
    requestIds[key as keyof typeof requestIds] += 1
  })
})

  return {
    activeTab,
    loading,
    dashData,
    subjects,
    accounts,
    vouchers,
    arRecords,
    apRecords,
    costCenters,
    standardCosts,
    costVariances,
    ratios,
    subjectDialog,
    subjectForm,
    createSubject,
    toggleSubject,
    accountDialog,
    accountForm,
    createFinanceAccount,
    freezeAccount,
    unfreezeAccount,
    closeAccount,
    voucherDialog,
    voucherForm,
    createVoucher,
    approveV,
    submitV,
    postV,
    arDialog,
    arForm,
    createAr,
    apDialog,
    apForm,
    createAp,
    statusTag,
    getStatusText,
    getSubjectTypeText,
    getDirectionText,
    getAccountTypeText,
    getVoucherTypeText,
    refreshAll
  }
}
