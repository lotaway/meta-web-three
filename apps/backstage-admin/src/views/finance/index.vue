<script setup lang="ts">
import { Refresh } from '@element-plus/icons-vue'
import { useI18n } from 'vue-i18n'
import { useFinanceDashboard } from './useFinanceDashboard'

const { t } = useI18n()

const {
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
} = useFinanceDashboard()
</script>

<template>
  <div class="fi-container">
    <div class="toolbar">
      <el-button :icon="Refresh" @click="refreshAll">{{ t('finance.refresh') }}</el-button>
    </div>

    <el-tabs v-model="activeTab" type="border-card">

      <el-tab-pane :label="t('finance.dashboard')"  name="dashboard">
        <el-row :gutter="16">
          <el-col :xs="24" :sm="12" :md="6"><el-card shadow="hover"><div class="stat-value">{{ dashData.accounts || 0 }}</div><div class="stat-label">{{ t('finance.accounts') }}</div></el-card></el-col>
          <el-col :xs="24" :sm="12" :md="6"><el-card shadow="hover"><div class="stat-value">{{ dashData.vouchers || 0 }}</div><div class="stat-label">{{ t('finance.vouchers') }}</div></el-card></el-col>
          <el-col :xs="24" :sm="12" :md="6"><el-card shadow="hover"><div class="stat-value">{{ dashData.cashPlans || 0 }}</div><div class="stat-label">{{ t('finance.cashPlans') }}</div></el-card></el-col>
          <el-col :xs="24" :sm="12" :md="6"><el-card shadow="hover"><div class="stat-value">{{ dashData.budgets || 0 }}</div><div class="stat-label">{{ t('finance.budgets') }}</div></el-card></el-col>
        </el-row>
        <el-row :gutter="16" style="margin-top:12px">
          <el-col :xs="24" :sm="12" :md="6"><el-card shadow="hover"><div class="stat-value">{{ dashData.overdueAr || 0 }}</div><div class="stat-label" style="color:#e6a23c">{{ t('finance.overdueAr') }}</div></el-card></el-col>
          <el-col :xs="24" :sm="12" :md="6"><el-card shadow="hover"><div class="stat-value">{{ dashData.overdueAp || 0 }}</div><div class="stat-label" style="color:#e6a23c">{{ t('finance.overdueAp') }}</div></el-card></el-col>
        </el-row>
      </el-tab-pane>

      <el-tab-pane :label="t('finance.accountSubjects')"  name="subjects">
        <div class="section-toolbar">
          <el-button type="primary" @click="subjectDialog = true">{{ t('finance.createSubject') }}</el-button>
        </div>
        <el-table :data="subjects" border stripe v-loading="loading">
          <el-table-column prop="subjectCode" :label="t('finance.code')"  width="110" />
          <el-table-column prop="subjectName" :label="t('finance.name')"  min-width="160" />
          <el-table-column prop="subjectType" :label="t('finance.type')"  width="100" />
          <el-table-column prop="level" :label="t('finance.level')"  width="60" />
          <el-table-column prop="balanceDirection" :label="t('finance.direction')"  width="80" />
          <el-table-column prop="status" :label="t('finance.status')"  width="80">
            <template #default="{ row }"><el-tag :type="statusTag(row.status)" size="small">{{ getStatusText(row.status) }}</el-tag></template>
          </el-table-column>
          <el-table-column :label="t('finance.actions')"  width="120">
            <template #default="{ row }">
              <el-button v-if="row.status === 'ACTIVE'" link type="warning" size="small" @click="toggleSubject(row.id, false)">{{ t('finance.disable') }}</el-button>
              <el-button v-else link type="success" size="small" @click="toggleSubject(row.id, true)">{{ t('finance.enable') }}</el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-tab-pane>

      <el-tab-pane :label="t('finance.accounts')"  name="accounts">
        <div class="section-toolbar">
          <el-button type="primary" @click="accountDialog = true">{{ t('finance.createAccount') }}</el-button>
        </div>
        <el-table :data="accounts" border stripe>
          <el-table-column prop="accountCode" :label="t('finance.code')"  width="110" />
          <el-table-column prop="accountName" :label="t('finance.name')"  min-width="160" />
          <el-table-column prop="accountType" :label="t('finance.type')"  width="90" />
          <el-table-column prop="currency" :label="t('finance.currency')"  width="70" />
          <el-table-column prop="balance" :label="t('finance.balance')"  width="110">
            <template #default="{ row }">{{ row.balance?.toLocaleString() }}</template>
          </el-table-column>
          <el-table-column prop="status" :label="t('finance.status')"  width="80">
            <template #default="{ row }"><el-tag :type="statusTag(row.status)" size="small">{{ getStatusText(row.status) }}</el-tag></template>
          </el-table-column>
          <el-table-column :label="t('finance.actions')"  width="160">
            <template #default="{ row }">
              <el-button v-if="row.status === 'ACTIVE'" link type="warning" size="small" @click="freezeAccount(row.id)">{{ t('finance.freeze') }}</el-button>
              <el-button v-if="row.status === 'FROZEN'" link type="success" size="small" @click="unfreezeAccount(row.id)">{{ t('finance.unfreeze') }}</el-button>
              <el-button v-if="row.status !== 'CLOSED'" link type="danger" size="small" @click="closeAccount(row.id)">{{ t('finance.close') }}</el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-tab-pane>

      <el-tab-pane :label="t('finance.vouchers')"  name="vouchers">
        <div class="section-toolbar">
          <el-button type="primary" @click="voucherDialog = true">{{ t('finance.createVoucher') }}</el-button>
        </div>
        <el-table :data="vouchers" border stripe>
          <el-table-column prop="voucherNo" :label="t('finance.number')"  width="130" />
          <el-table-column prop="voucherType" :label="t('finance.type')"  width="90" />
          <el-table-column prop="totalDebit" :label="t('finance.totalDebit')"  width="110">
            <template #default="{ row }">{{ row.totalDebit?.toLocaleString() }}</template>
          </el-table-column>
          <el-table-column prop="totalCredit" :label="t('finance.totalCredit')"  width="110">
            <template #default="{ row }">{{ row.totalCredit?.toLocaleString() }}</template>
          </el-table-column>
          <el-table-column prop="status" :label="t('finance.status')"  width="100">
            <template #default="{ row }"><el-tag :type="statusTag(row.status)" size="small">{{ getStatusText(row.status) }}</el-tag></template>
          </el-table-column>
          <el-table-column :label="t('finance.actions')"  width="280">
            <template #default="{ row }">
              <el-button v-if="row.status === 'DRAFT'" link type="primary" size="small" @click="submitV(row.id)">{{ t('finance.submit') }}</el-button>
              <el-button v-if="row.status === 'SUBMITTED'" link type="success" size="small" @click="approveV(row.id)">{{ t('finance.approve') }}</el-button>
              <el-button v-if="row.status === 'APPROVED'" link type="primary" size="small" @click="postV(row.id)">{{ t('finance.post') }}</el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-tab-pane>

      <el-tab-pane :label="t('finance.arAp')"  name="arap">
        <el-tabs>
          <el-tab-pane :label="t('finance.accountsReceivable')"  name="ar">
            <div class="section-toolbar"><el-button type="primary" @click="arDialog = true">{{ t('finance.createAr') }}</el-button></div>
            <el-table :data="arRecords" border stripe>
              <el-table-column prop="documentCode" :label="t('finance.documentCode')"  width="130" />
              <el-table-column prop="customerOrSupplierName" :label="t('finance.customer')"  min-width="150" />
              <el-table-column prop="amount" :label="t('finance.amount')"  width="110" />
              <el-table-column prop="balance" :label="t('finance.balance')"  width="110" />
              <el-table-column prop="status" :label="t('finance.status')"  width="90"><template #default="{ row }"><el-tag :type="statusTag(row.status)" size="small">{{ getStatusText(row.status) }}</el-tag></template></el-table-column>
              <el-table-column prop="dueDate" :label="t('finance.dueDate')"  width="110" />
            </el-table>
          </el-tab-pane>
          <el-tab-pane :label="t('finance.accountsPayable')"  name="ap">
            <div class="section-toolbar"><el-button type="primary" @click="apDialog = true">{{ t('finance.createAp') }}</el-button></div>
            <el-table :data="apRecords" border stripe>
              <el-table-column prop="documentCode" :label="t('finance.documentCode')"  width="130" />
              <el-table-column prop="customerOrSupplierName" :label="t('finance.supplier')"  min-width="150" />
              <el-table-column prop="amount" :label="t('finance.amount')"  width="110" />
              <el-table-column prop="balance" :label="t('finance.balance')"  width="110" />
              <el-table-column prop="status" :label="t('finance.status')"  width="90"><template #default="{ row }"><el-tag :type="statusTag(row.status)" size="small">{{ getStatusText(row.status) }}</el-tag></template></el-table-column>
              <el-table-column prop="dueDate" :label="t('finance.dueDate')"  width="110" />
            </el-table>
          </el-tab-pane>
        </el-tabs>
      </el-tab-pane>

      <el-tab-pane :label="t('finance.costAccounting')"  name="cost">
        <el-tabs>
          <el-tab-pane :label="t('finance.costCenters')"  name="cc">
            <el-table :data="costCenters" border stripe>
              <el-table-column prop="code" :label="t('finance.code')"  width="110" />
              <el-table-column prop="name" :label="t('finance.name')"  min-width="180" />
              <el-table-column prop="type" :label="t('finance.type')"  width="100" />
              <el-table-column prop="status" :label="t('finance.status')"  width="80"><template #default="{ row }"><el-tag :type="statusTag(row.status)" size="small">{{ getStatusText(row.status) }}</el-tag></template></el-table-column>
            </el-table>
          </el-tab-pane>
          <el-tab-pane :label="t('finance.standardCosts')"  name="sc">
            <el-table :data="standardCosts" border stripe>
              <el-table-column prop="id" :label="t('finance.id')"  width="60" />
              <el-table-column prop="productCode" :label="t('finance.product')"  width="120" />
              <el-table-column prop="materialCost" :label="t('finance.material')"  width="110" />
              <el-table-column prop="laborCost" :label="t('finance.labor')"  width="110" />
              <el-table-column prop="overheadCost" :label="t('finance.overhead')"  width="110" />
              <el-table-column prop="totalCost" :label="t('finance.total')"  width="110" />
            </el-table>
          </el-tab-pane>
          <el-tab-pane :label="t('finance.costVariances')"  name="cv">
            <el-table :data="costVariances" border stripe>
              <el-table-column prop="id" :label="t('finance.id')"  width="60" />
              <el-table-column prop="productCode" :label="t('finance.product')"  width="120" />
              <el-table-column prop="varianceType" :label="t('finance.type')"  width="120" />
              <el-table-column prop="varianceAmount" :label="t('finance.amount')"  width="110" />
              <el-table-column prop="variancePercentage" :label="t('finance.percentage')"  width="80" />
            </el-table>
          </el-tab-pane>
        </el-tabs>
      </el-tab-pane>

      <el-tab-pane :label="t('finance.financialRatios')"  name="ratios">
        <el-table :data="ratios" border stripe>
          <el-table-column prop="ratioCode" :label="t('finance.code')"  width="120" />
          <el-table-column prop="ratioName" :label="t('finance.name')"  min-width="200" />
          <el-table-column prop="value" :label="t('finance.value')"  width="120" />
          <el-table-column prop="period" :label="t('finance.period')"  width="100" />
          <el-table-column prop="benchmark" :label="t('finance.benchmark')"  width="120" />
        </el-table>
      </el-tab-pane>
    </el-tabs>

    <el-dialog class="responsive-dialog" v-model="subjectDialog" :title="t('finance.createSubject')"  width="min(450px, calc(100vw - 32px))">
      <el-form :model="subjectForm" label-width="120px">
        <el-form-item :label="t('finance.code')" ><el-input v-model="subjectForm.subjectCode" /></el-form-item>
        <el-form-item :label="t('finance.name')" ><el-input v-model="subjectForm.subjectName" /></el-form-item>
        <el-form-item :label="t('finance.type')" >
          <el-select v-model="subjectForm.subjectType" style="width:100%">
            <el-option :label="t('finance.asset')"  value="ASSET" /><el-option :label="t('finance.liability')"  value="LIABILITY" />
            <el-option :label="t('finance.equity')"  value="EQUITY" /><el-option :label="t('finance.revenue')"  value="REVENUE" />
            <el-option :label="t('finance.expense')"  value="EXPENSE" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('finance.direction')" >
          <el-select v-model="subjectForm.balanceDirection" style="width:100%">
            <el-option :label="t('finance.debit')"  value="DEBIT" /><el-option :label="t('finance.credit')"  value="CREDIT" />
          </el-select>
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="subjectDialog = false">{{ t('finance.cancel') }}</el-button>
        <el-button type="primary" @click="createSubject">{{ t('finance.create') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog class="responsive-dialog" v-model="accountDialog" :title="t('finance.createAccount')"  width="min(450px, calc(100vw - 32px))">
      <el-form :model="accountForm" label-width="120px">
        <el-form-item :label="t('finance.code')" ><el-input v-model="accountForm.accountCode" /></el-form-item>
        <el-form-item :label="t('finance.name')" ><el-input v-model="accountForm.accountName" /></el-form-item>
        <el-form-item :label="t('finance.type')" >
          <el-select v-model="accountForm.accountType" style="width:100%">
            <el-option :label="t('finance.cash')"  value="CASH" /><el-option :label="t('finance.bank')"  value="BANK" />
            <el-option :label="t('finance.receivable')"  value="RECEIVABLE" /><el-option :label="t('finance.payable')"  value="PAYABLE" />
            <el-option :label="t('finance.fixedAsset')"  value="FIXED_ASSET" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('finance.currency')" >
          <el-select v-model="accountForm.currency" style="width:100%">
            <el-option :label="t('finance.cny')"  value="CNY" /><el-option :label="t('finance.usd')"  value="USD" /><el-option :label="t('finance.eur')"  value="EUR" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('finance.description')" ><el-input v-model="accountForm.description" type="textarea" :rows="2" /></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="accountDialog = false">{{ t('finance.cancel') }}</el-button>
        <el-button type="primary" @click="createFinanceAccount">{{ t('finance.create') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog class="responsive-dialog" v-model="voucherDialog" :title="t('finance.createVoucher')"  width="min(450px, calc(100vw - 32px))">
      <el-form :model="voucherForm" label-width="120px">
        <el-form-item :label="t('finance.voucherNumber')" ><el-input v-model="voucherForm.voucherNo" /></el-form-item>
        <el-form-item :label="t('finance.type')" >
          <el-select v-model="voucherForm.voucherType" style="width:100%">
            <el-option :label="t('finance.general')"  value="GENERAL" /><el-option :label="t('finance.payment')"  value="PAYMENT" />
            <el-option :label="t('finance.receipt')"  value="RECEIPT" /><el-option :label="t('finance.transfer')"  value="TRANSFER" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('finance.remark')" ><el-input v-model="voucherForm.remark" type="textarea" :rows="2" /></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="voucherDialog = false">{{ t('finance.cancel') }}</el-button>
        <el-button type="primary" @click="createVoucher">{{ t('finance.create') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog class="responsive-dialog" v-model="arDialog" :title="t('finance.createAr')"  width="min(400px, calc(100vw - 32px))">
      <el-form :model="arForm" label-width="130px">
        <el-form-item :label="t('finance.customer')" ><el-input v-model="arForm.customerOrSupplierName" /></el-form-item>
        <el-form-item :label="t('finance.amount')" ><el-input-number v-model="arForm.amount" :min="0" style="width:100%" /></el-form-item>
        <el-form-item :label="t('finance.dueDate')" ><el-input v-model="arForm.dueDate" :placeholder="t('finance.datePlaceholder')" /></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="arDialog = false">{{ t('finance.cancel') }}</el-button>
        <el-button type="primary" @click="createAr">{{ t('finance.create') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog class="responsive-dialog" v-model="apDialog" :title="t('finance.createAp')"  width="min(400px, calc(100vw - 32px))">
      <el-form :model="apForm" label-width="130px">
        <el-form-item :label="t('finance.supplier')" ><el-input v-model="apForm.customerOrSupplierName" /></el-form-item>
        <el-form-item :label="t('finance.amount')" ><el-input-number v-model="apForm.amount" :min="0" style="width:100%" /></el-form-item>
        <el-form-item :label="t('finance.dueDate')" ><el-input v-model="apForm.dueDate" :placeholder="t('finance.datePlaceholder')" /></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="apDialog = false">{{ t('finance.cancel') }}</el-button>
        <el-button type="primary" @click="createAp">{{ t('finance.create') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.fi-container { padding: 20px; }
.toolbar { margin-bottom: 16px; }
.stat-value { font-size: 28px; font-weight: bold; color: #303133; text-align: center; }
.stat-label { font-size: 14px; color: #909399; text-align: center; margin-top: 5px; }
.section-toolbar { margin-bottom: 12px; }
@media (max-width: 768px) {
  :deep(.responsive-dialog .el-form-item) {
    display: flex;
    flex-direction: column;
    align-items: stretch;
  }

  :deep(.responsive-dialog .el-form-item__label) {
    width: 100% !important;
    text-align: left;
  }

  :deep(.responsive-dialog .el-form-item__content) {
    width: 100%;
    margin-left: 0 !important;
  }

  :deep(.responsive-dialog .el-input),
  :deep(.responsive-dialog .el-select),
  :deep(.responsive-dialog .el-input-number) {
    max-width: 100%;
  }
}
</style>
