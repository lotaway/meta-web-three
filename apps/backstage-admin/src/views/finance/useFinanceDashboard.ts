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

interface FinanceDashboardData {
  accounts: number
  vouchers: number
  cashPlans: number
  budgets: number
  overdueAr: number
  overdueAp: number
}

type Translate = (key: string) => string

class FinanceDashboardController {
  private t: Translate
  private disposed = false
  private requestIds = {
    dashboard: 0,
    subjects: 0,
    accounts: 0,
    vouchers: 0,
    arAp: 0,
    cost: 0,
    ratios: 0,
  }

  activeTab = ref('dashboard')
  loading = ref(false)
  dashData = ref<FinanceDashboardData>({
    accounts: 0,
    vouchers: 0,
    cashPlans: 0,
    budgets: 0,
    overdueAr: 0,
    overdueAp: 0
  })
  subjects = ref<AccountSubject[]>([])
  accounts = ref<Account[]>([])
  vouchers = ref<Voucher[]>([])
  arRecords = ref<ArApRecord[]>([])
  apRecords = ref<ArApRecord[]>([])
  costCenters = ref<CostCenter[]>([])
  standardCosts = ref<StandardCost[]>([])
  costVariances = ref<CostVariance[]>([])
  ratios = ref<FinancialRatio[]>([])
  subjectDialog = ref(false)
  subjectForm = ref({ subjectCode: '', subjectName: '', subjectType: 'ASSET', level: 1, balanceDirection: 'DEBIT' })
  accountDialog = ref(false)
  accountForm = ref({ accountCode: '', accountName: '', accountType: 'CASH', currency: 'CNY', description: '' })
  voucherDialog = ref(false)
  voucherForm = ref({ voucherNo: '', voucherType: 'GENERAL', remark: '' })
  arDialog = ref(false)
  arForm = ref({ customerOrSupplierName: '', amount: 0, dueDate: '' })
  apDialog = ref(false)
  apForm = ref({ customerOrSupplierName: '', amount: 0, dueDate: '' })

  constructor(t: Translate) {
    this.t = t
  }

  reportLoadFailure(results: readonly { status: 'fulfilled' | 'rejected' }[]) {
    if (results.some(result => result.status === 'rejected')) {
      ElMessage.error(this.t('common.loadFailed'))
    }
  }

  reportOperationFailure(error: unknown) {
    console.error('Finance dashboard operation failed:', error)
    ElMessage.error(this.t('message.operationFailed'))
  }

  async loadDashboard() {
    if (this.disposed) return
    const requestId = ++this.requestIds.dashboard
    const results = await Promise.allSettled([
      listCashPlansAPI({}),
      listBudgetsAPI({}),
      listAccountsAPI({}),
      listVouchersAPI({})
    ])
    if (this.disposed || requestId !== this.requestIds.dashboard) return
    const [cashPlans, budgets, financeAccounts, financeVouchers] = results
    if (cashPlans.status === 'fulfilled') this.dashData.value.cashPlans = cashPlans.value.data?.length || 0
    if (budgets.status === 'fulfilled') this.dashData.value.budgets = budgets.value.data?.length || 0
    if (financeAccounts.status === 'fulfilled') this.dashData.value.accounts = financeAccounts.value.data?.length || 0
    if (financeVouchers.status === 'fulfilled') this.dashData.value.vouchers = financeVouchers.value.data?.length || 0
    this.reportLoadFailure(results)
  }

  async loadSubjects() {
    if (this.disposed) return
    const requestId = ++this.requestIds.subjects
    this.loading.value = true
    try {
      const res = await listSubjectsAPI({})
      if (!this.disposed && requestId === this.requestIds.subjects) this.subjects.value = res.data || []
    } catch (error: unknown) {
      if (!this.disposed && requestId === this.requestIds.subjects) {
        console.error('Failed to load account subjects:', error)
        ElMessage.error(this.t('common.loadFailed'))
      }
    } finally {
      if (!this.disposed && requestId === this.requestIds.subjects) this.loading.value = false
    }
  }

  async createSubject() {
    try {
      await createSubjectAPI(this.subjectForm.value)
      ElMessage.success(this.t('finance.created'))
      this.subjectDialog.value = false
      await this.loadSubjects()
    } catch (error: unknown) {
      this.reportOperationFailure(error)
    }
  }

  async toggleSubject(id: number, enable: boolean) {
    try {
      if (enable) await enableSubjectAPI(id)
      else await disableSubjectAPI(id)
      ElMessage.success(this.t('finance.updated'))
      await this.loadSubjects()
    } catch (error: unknown) {
      this.reportOperationFailure(error)
    }
  }

  async loadFinanceAccounts() {
    if (this.disposed) return
    const requestId = ++this.requestIds.accounts
    try {
      const res = await listAccountsAPI({})
      if (!this.disposed && requestId === this.requestIds.accounts) this.accounts.value = res.data || []
    } catch (error: unknown) {
      if (!this.disposed && requestId === this.requestIds.accounts) {
        console.error('Failed to load finance accounts:', error)
        ElMessage.error(this.t('common.loadFailed'))
      }
    }
  }

  async createFinanceAccount() {
    try {
      await createAccountAPI(this.accountForm.value)
      ElMessage.success(this.t('finance.created'))
      this.accountDialog.value = false
      await this.loadFinanceAccounts()
    } catch (error: unknown) {
      this.reportOperationFailure(error)
    }
  }

  async runAccountAction(action: () => Promise<unknown>) {
    try {
      await action()
      await this.loadFinanceAccounts()
    } catch (error: unknown) {
      this.reportOperationFailure(error)
    }
  }

  freezeAccount(id: number) { return this.runAccountAction(() => freezeAccountAPI(id)) }
  unfreezeAccount(id: number) { return this.runAccountAction(() => unfreezeAccountAPI(id)) }
  closeAccount(id: number) { return this.runAccountAction(() => closeAccountAPI(id)) }

  async loadVouchers() {
    if (this.disposed) return
    const requestId = ++this.requestIds.vouchers
    try {
      const res = await listVouchersAPI({})
      if (!this.disposed && requestId === this.requestIds.vouchers) this.vouchers.value = res.data || []
    } catch (error: unknown) {
      if (!this.disposed && requestId === this.requestIds.vouchers) {
        console.error('Failed to load vouchers:', error)
        ElMessage.error(this.t('common.loadFailed'))
      }
    }
  }

  async createVoucher() {
    try {
      await createVoucherAPI(this.voucherForm.value)
      ElMessage.success(this.t('finance.created'))
      this.voucherDialog.value = false
      await this.loadVouchers()
    } catch (error: unknown) {
      this.reportOperationFailure(error)
    }
  }

  async approveV(id: number) {
    try {
      const { value } = await ElMessageBox.prompt(this.t('finance.approverPrompt'), this.t('finance.approveVoucher'))
      if (!value) return
      await approveVoucherAPI(id, value)
      ElMessage.success(this.t('finance.approved'))
      await this.loadVouchers()
    } catch (error: unknown) {
      if (error !== 'cancel' && error !== 'close') this.reportOperationFailure(error)
    }
  }

  async submitV(id: number) {
    try {
      await submitVoucherAPI(id)
      ElMessage.success(this.t('finance.submitted'))
      await this.loadVouchers()
    } catch (error: unknown) {
      this.reportOperationFailure(error)
    }
  }

  async postV(id: number) {
    try {
      await postVoucherAPI(id)
      ElMessage.success(this.t('finance.posted'))
      await this.loadVouchers()
    } catch (error: unknown) {
      this.reportOperationFailure(error)
    }
  }

  async loadArAp() {
    if (this.disposed) return
    const requestId = ++this.requestIds.arAp
    const results = await Promise.allSettled([
      listArAPI(),
      listApAPI(),
      getOverdueArAPI(),
      getOverdueApAPI()
    ])
    if (this.disposed || requestId !== this.requestIds.arAp) return
    const [ar, ap, overdueAr, overdueAp] = results
    if (ar.status === 'fulfilled') this.arRecords.value = ar.value.data || []
    if (ap.status === 'fulfilled') this.apRecords.value = ap.value.data || []
    if (overdueAr.status === 'fulfilled') this.dashData.value.overdueAr = overdueAr.value.data?.length || 0
    if (overdueAp.status === 'fulfilled') this.dashData.value.overdueAp = overdueAp.value.data?.length || 0
    this.reportLoadFailure(results)
  }

  async createAr() {
    try {
      await createArAPI(this.arForm.value)
      ElMessage.success(this.t('finance.arCreated'))
      this.arDialog.value = false
      await this.loadArAp()
    } catch (error: unknown) {
      this.reportOperationFailure(error)
    }
  }

  async createAp() {
    try {
      await createApAPI(this.apForm.value)
      ElMessage.success(this.t('finance.apCreated'))
      this.apDialog.value = false
      await this.loadArAp()
    } catch (error: unknown) {
      this.reportOperationFailure(error)
    }
  }

  async loadCost() {
    if (this.disposed) return
    const requestId = ++this.requestIds.cost
    const results = await Promise.allSettled([
      listCostCentersAPI(),
      listStandardCostsAPI(),
      listCostVariancesAPI()
    ])
    if (this.disposed || requestId !== this.requestIds.cost) return
    const [centers, standard, variances] = results
    if (centers.status === 'fulfilled') this.costCenters.value = centers.value.data || []
    if (standard.status === 'fulfilled') this.standardCosts.value = standard.value.data || []
    if (variances.status === 'fulfilled') this.costVariances.value = variances.value.data || []
    this.reportLoadFailure(results)
  }

  async loadRatios() {
    if (this.disposed) return
    const requestId = ++this.requestIds.ratios
    try {
      const res = await listRatiosAPI()
      if (!this.disposed && requestId === this.requestIds.ratios) this.ratios.value = res.data || []
    } catch (error: unknown) {
      if (!this.disposed && requestId === this.requestIds.ratios) {
        console.error('Failed to load financial ratios:', error)
        ElMessage.error(this.t('common.loadFailed'))
      }
    }
  }

  refreshAll() {
    if (this.disposed) return
    void this.loadDashboard()
    void this.loadSubjects()
    void this.loadFinanceAccounts()
    void this.loadVouchers()
    void this.loadArAp()
    void this.loadCost()
    void this.loadRatios()
  }

  getStatusText(status?: string) {
    const statuses: Record<string, string> = {
      ACTIVE: this.t('finance.statusActive'),
      INACTIVE: this.t('finance.statusInactive'),
      PENDING: this.t('finance.statusPending'),
      SUBMITTED: this.t('finance.statusSubmitted'),
      APPROVED: this.t('finance.statusApproved'),
      REJECTED: this.t('finance.statusRejected'),
      POSTED: this.t('finance.statusPosted'),
      CLOSED: this.t('finance.statusClosed'),
      DRAFT: this.t('finance.statusDraft'),
      OVERDUE: this.t('finance.statusOverdue'),
      FROZEN: this.t('finance.statusFrozen')
    }
    return statuses[status || ''] || status || '-'
  }

  getSubjectTypeText(type: string) {
    const types: Record<string, string> = {
      ASSET: this.t('finance.asset'),
      LIABILITY: this.t('finance.liability'),
      EQUITY: this.t('finance.equity'),
      REVENUE: this.t('finance.revenue'),
      EXPENSE: this.t('finance.expense')
    }
    return types[type] || type
  }

  getDirectionText(direction: string) {
    return direction === 'DEBIT'
      ? this.t('finance.debit')
      : direction === 'CREDIT'
        ? this.t('finance.credit')
        : direction
  }

  getAccountTypeText(type: string) {
    const types: Record<string, string> = {
      CASH: this.t('finance.cash'),
      BANK: this.t('finance.bank'),
      RECEIVABLE: this.t('finance.receivable'),
      PAYABLE: this.t('finance.payable'),
      FIXED_ASSET: this.t('finance.fixedAsset')
    }
    return types[type] || type
  }

  getVoucherTypeText(type: string) {
    const types: Record<string, string> = {
      GENERAL: this.t('finance.general'),
      PAYMENT: this.t('finance.payment'),
      RECEIPT: this.t('finance.receipt'),
      TRANSFER: this.t('finance.transfer')
    }
    return types[type] || type
  }

  statusTag(status?: string): TagType {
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

  registerLifecycle() {
    onMounted(() => this.refreshAll())
    onBeforeUnmount(() => {
      this.disposed = true
      Object.keys(this.requestIds).forEach(key => {
        this.requestIds[key as keyof typeof this.requestIds] += 1
      })
    })
  }

  exposeData() {
    return {
      activeTab: this.activeTab,
      loading: this.loading,
      dashData: this.dashData,
      subjects: this.subjects,
      accounts: this.accounts,
      vouchers: this.vouchers,
      arRecords: this.arRecords,
      apRecords: this.apRecords,
      costCenters: this.costCenters,
      standardCosts: this.standardCosts,
      costVariances: this.costVariances,
      ratios: this.ratios,
    }
  }

  exposeForms() {
    return {
      subjectDialog: this.subjectDialog,
      subjectForm: this.subjectForm,
      accountDialog: this.accountDialog,
      accountForm: this.accountForm,
      voucherDialog: this.voucherDialog,
      voucherForm: this.voucherForm,
      arDialog: this.arDialog,
      arForm: this.arForm,
      apDialog: this.apDialog,
      apForm: this.apForm,
    }
  }

  exposeActions() {
    return {
      createSubject: () => this.createSubject(),
      toggleSubject: (id: number, enable: boolean) => this.toggleSubject(id, enable),
      createFinanceAccount: () => this.createFinanceAccount(),
      freezeAccount: (id: number) => this.freezeAccount(id),
      unfreezeAccount: (id: number) => this.unfreezeAccount(id),
      closeAccount: (id: number) => this.closeAccount(id),
      createVoucher: () => this.createVoucher(),
      approveV: (id: number) => this.approveV(id),
      submitV: (id: number) => this.submitV(id),
      postV: (id: number) => this.postV(id),
      createAr: () => this.createAr(),
      createAp: () => this.createAp(),
    }
  }

  exposeFormatters() {
    return {
      statusTag: (status?: string) => this.statusTag(status),
      getStatusText: (status?: string) => this.getStatusText(status),
      getSubjectTypeText: (type: string) => this.getSubjectTypeText(type),
      getDirectionText: (direction: string) => this.getDirectionText(direction),
      getAccountTypeText: (type: string) => this.getAccountTypeText(type),
      getVoucherTypeText: (type: string) => this.getVoucherTypeText(type),
      refreshAll: () => this.refreshAll(),
    }
  }
}

export const useFinanceDashboard = () => {
  const { t } = useI18n()
  const controller = new FinanceDashboardController(key => t(key))
  controller.registerLifecycle()
  return {
    ...controller.exposeData(),
    ...controller.exposeForms(),
    ...controller.exposeActions(),
    ...controller.exposeFormatters(),
  }
}
