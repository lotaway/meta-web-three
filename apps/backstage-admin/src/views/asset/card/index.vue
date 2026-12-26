<script setup lang="ts"><script setup lang="ts">
import { t } from '@/locales'
import type { FixedAsset } from '@/apis/asset'
import { useAssetCardManagement } from './useAssetCardManagement'

const {
  loading,
  statsLoading,
  dialogVisible,
  transferDialogVisible,
  dialogTitle,
  isEdit,
  currentId,
  statistics,
  assetList,
  total,
  currentPage,
  pageSize,
  searchParams,
  createAssetForm,
  formData,
  transferForm,
  rules,
  formRef,
  transferFormRef,
  statusOptions,
  categoryOptions,
  depreciationMethodOptions,
  formatMoney,
  getStatusLabel,
  getStatusType,
  getDepreciationMethodLabel,
  loadStatistics,
  loadData,
  handleSearch,
  handleReset,
  handlePageChange,
  handleSizeChange,
  handleAdd,
  handleEdit,
  handleDelete,
  handleTransfer,
  saveAsset,
  submitForm,
  submitTransfer,
  resetForm,
  cancelDialog
} = useAssetCardManagement()
</script>

<template>
  <div class="asset-card-container">
    <!-- Statistics Cards -->
    <el-row :gutter="20" class="stats-row">
      <el-col :span="6">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-content">
            <div class="stat-label">Total Assets</div>
            <div class="stat-value">{{ statistics.totalCount }}</div>
          </div>
        </el-card>
      </el-col>
      <el-col :span="6">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-content">
            <div class="stat-label">Original Value</div>
            <div class="stat-value">¥{{ formatMoney(statistics.totalOriginalValue) }}</div>
          </div>
        </el-card>
      </el-col>
      <el-col :span="6">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-content">
            <div class="stat-label">Net Value</div>
            <div class="stat-value">¥{{ formatMoney(statistics.totalNetValue) }}</div>
          </div>
        </el-card>
      </el-col>
      <el-col :span="6">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-content">
            <div class="stat-label">Accumulated Depreciation</div>
            <div class="stat-value">¥{{ formatMoney(statistics.totalAccumulatedDepreciation) }}</div>
          </div>
        </el-card>
      </el-col>
    </el-row>

    <!-- Search Bar -->
    <el-card class="search-card">
      <el-form :model="searchParams" inline>
        <el-form-item label="Status">
          <el-select v-model="searchParams.status" placeholder="Select Status" clearable>
            <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item label="Category">
          <el-select v-model="searchParams.category" placeholder="Select Category" clearable>
            <el-option v-for="item in categoryOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" @click="handleSearch">Search</el-button>
          <el-button @click="handleReset">Reset</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <!-- Action Bar -->
    <el-card class="table-card">
      <div class="table-header">
        <el-button type="primary" @click="handleAdd">Add Asset</el-button>
      </div>

      <!-- Table -->
      <el-table :data="assetList" v-loading="loading" stripe>
        <el-table-column prop="assetCode" label="Asset Code" width="120" />
        <el-table-column prop="assetName" label="Asset Name" min-width="150" />
        <el-table-column prop="assetCategory" label="Category" width="130">
          <template #default="{ row }">
            <el-tag>{{ categoryOptions.find(c => c.value === row.assetCategory)?.label || row.assetCategory }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="originalValue" label="Original Value" width="130" align="right">
          <template #default="{ row }">
            ¥{{ formatMoney(row.originalValue) }}
          </template>
        </el-table-column>
        <el-table-column prop="accumulatedDepreciation" label="Accumulated" width="130" align="right">
          <template #default="{ row }">
            ¥{{ formatMoney(row.accumulatedDepreciation) }}
          </template>
        </el-table-column>
        <el-table-column prop="netValue" label="Net Value" width="130" align="right">
          <template #default="{ row }">
            ¥{{ formatMoney(row.netValue) }}
          </template>
        </el-table-column>
        <el-table-column prop="status" label="Status" width="120">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)">{{ getStatusLabel(row.status) }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="departmentName" label="Department" width="120" />
        <el-table-column prop="location" label="Location" width="120" />
        <el-table-column label="Actions" width="180" fixed="right">
          <template #default="{ row }">
            <el-button type="primary" link @click="handleEdit(row as FixedAsset)">Edit</el-button>
            <el-button type="warning" link @click="handleTransfer(row as FixedAsset)" :disabled="row.status === 'DISPOSED'">Transfer</el-button>
            <el-button type="danger" link @click="handleDelete(row as FixedAsset)" :disabled="row.status === 'DISPOSED'">Delete</el-button>
          </template>
        </el-table-column>
      </el-table>

      <!-- Pagination -->
      <el-pagination
        v-model:current-page="currentPage"
        v-model:page-size="pageSize"
        :total="total"
        :page-sizes="[10, 20, 50, 100]"
        layout="total, sizes, prev, pager, next, jumper"
        @current-change="handlePageChange"
        @size-change="handleSizeChange"
        class="pagination"
      />
    </el-card>

    <!-- Add/Edit Dialog -->
    <el-dialog v-model="dialogVisible" :title="dialogTitle" width="800px" destroy-on-close>
      <el-form ref="formRef" :model="formData" :rules="rules" label-width="140px">
        <el-row :gutter="20">
          <el-col :span="12">
            <el-form-item label="Asset Code" prop="assetCode">
              <el-input v-model="formData.assetCode" placeholder="Enter asset code" />
            </el-form-item>
          </el-col>
          <el-col :span="12">
            <el-form-item label="Asset Name" prop="assetName">
              <el-input v-model="formData.assetName" placeholder="Enter asset name" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :span="12">
            <el-form-item label="Category" prop="assetCategory">
              <el-select v-model="formData.assetCategory" placeholder="Select category">
                <el-option v-for="item in categoryOptions" :key="item.value" :label="item.label" :value="item.value" />
              </el-select>
            </el-form-item>
          </el-col>
          <el-col :span="12">
            <el-form-item label="Specification">
              <el-input v-model="formData.specification" placeholder="Enter specification" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :span="12">
            <el-form-item label="Model">
              <el-input v-model="formData.model" placeholder="Enter model" />
            </el-form-item>
          </el-col>
          <el-col :span="12">
            <el-form-item label="Serial Number">
              <el-input v-model="formData.serialNumber" placeholder="Enter serial number" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :span="12">
            <el-form-item label="Purchase Date" prop="purchaseDate">
              <el-date-picker v-model="formData.purchaseDate" type="date" placeholder="Select date" value-format="YYYY-MM-DD" style="width: 100%" />
            </el-form-item>
          </el-col>
          <el-col :span="12">
            <el-form-item label="Original Value" prop="originalValue">
              <el-input-number v-model="formData.originalValue" :min="0" :precision="2" style="width: 100%" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :span="12">
            <el-form-item label="Residual Value">
              <el-input-number v-model="formData.residualValue" :min="0" :precision="2" style="width: 100%" />
            </el-form-item>
          </el-col>
          <el-col :span="12">
            <el-form-item label="Useful Life (Years)" prop="usefulLife">
              <el-input-number v-model="formData.usefulLife" :min="1" :max="50" style="width: 100%" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :span="12">
            <el-form-item label="Depreciation Method" prop="depreciationMethod">
              <el-select v-model="formData.depreciationMethod" placeholder="Select method" style="width: 100%">
                <el-option v-for="item in depreciationMethodOptions" :key="item.value" :label="item.label" :value="item.value" />
              </el-select>
            </el-form-item>
          </el-col>
          <el-col :span="12">
            <el-form-item label="Department Name">
              <el-input v-model="formData.departmentName" placeholder="Enter department name" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :span="12">
            <el-form-item label="Location">
              <el-input v-model="formData.location" placeholder="Enter location" />
            </el-form-item>
          </el-col>
          <el-col :span="12">
            <el-form-item label="Custodian">
              <el-input v-model="formData.custodian" placeholder="Enter custodian" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :span="24">
            <el-form-item label="Remark">
              <el-input v-model="formData.remark" type="textarea" :rows="2" placeholder="Enter remark" />
            </el-form-item>
          </el-col>
        </el-row>
      </el-form>
      <template #footer>
        <el-button @click="cancelDialog">Cancel</el-button>
        <el-button type="primary" @click="submitForm">Confirm</el-button>
      </template>
    </el-dialog>

    <!-- Transfer Dialog -->
    <el-dialog v-model="transferDialogVisible" title="Asset Transfer" width="500px" destroy-on-close>
      <el-form ref="transferFormRef" :model="transferForm" label-width="140px">
        <el-form-item label="New Department ID">
          <el-input-number v-model="transferForm.newDepartmentId" :min="0" style="width: 100%" />
        </el-form-item>
        <el-form-item label="New Department Name">
          <el-input v-model="transferForm.newDepartmentName" placeholder="Enter department name" />
        </el-form-item>
        <el-form-item label="New Location">
          <el-input v-model="transferForm.newLocation" placeholder="Enter location" />
        </el-form-item>
        <el-form-item label="New Custodian">
          <el-input v-model="transferForm.newCustodian" placeholder="Enter custodian" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="transferDialogVisible = false">Cancel</el-button>
        <el-button type="primary" @click="submitTransfer">Confirm</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.asset-card-container {
  padding: 20px;
}

.stats-row {
  margin-bottom: 20px;
}

.stat-card {
  text-align: center;
}

.stat-content {
  padding: 10px;
}

.stat-label {
  font-size: 14px;
  color: #909399;
  margin-bottom: 8px;
}

.stat-value {
  font-size: 24px;
  font-weight: bold;
  color: #303133;
}

.search-card {
  margin-bottom: 20px;
}

.table-card {
  margin-bottom: 20px;
}

.table-header {
  margin-bottom: 15px;
}

.pagination {
  margin-top: 20px;
  justify-content: flex-end;
}
</style>