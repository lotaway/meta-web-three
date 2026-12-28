import { defineStore } from 'pinia'
import { ref } from 'vue'
import { ElMessage } from 'element-plus'
import type {
  PokayokeRule,
  RuleStatus,
  RuleType,
  CreateRuleRequest,
  UpdateRuleRequest,
} from '@/apis/pokayokeRule'
import {
  getRuleListAPI,
  getRuleByIdAPI,
  createRuleAPI,
  updateRuleAPI,
  deleteRuleAPI,
  activateRuleAPI,
  deactivateRuleAPI,
  getActiveRulesAPI,
  getRulesByWorkstationAPI,
} from '@/apis/pokayokeRule'

export const usePokayokeRuleStore = defineStore('pokayokeRule', () => {
  const rules = ref<PokayokeRule[]>([])
  const currentRule = ref<PokayokeRule | null>(null)
  const loading = ref(false)
  const total = ref(0)

  async function fetchRules(params?: { status?: RuleStatus; ruleType?: RuleType }) {
    loading.value = true
    try {
      const res = await getRuleListAPI(params)
      const data = res.data
      rules.value = data || []
      total.value = data?.length || 0
    } catch (error) {
      ElMessage.error('Failed to fetch rules')
      rules.value = []
      total.value = 0
    } finally {
      loading.value = false
    }
  }

  async function fetchRuleById(id: number) {
    loading.value = true
    try {
      const res = await getRuleByIdAPI(id)
      const data = res.data
      currentRule.value = data
      return data
    } catch (error) {
      ElMessage.error('Failed to fetch rule')
      currentRule.value = null
      return null
    } finally {
      loading.value = false
    }
  }

  async function createRule(rule: CreateRuleRequest) {
    const res = await createRuleAPI(rule)
    const data = res.data
    rules.value.push(data)
    return data
  }

  async function updateRule(id: number, rule: UpdateRuleRequest) {
    const res = await updateRuleAPI(id, rule)
    const data = res.data
    const index = rules.value.findIndex(r => r.id === id)
    if (index !== -1) {
      rules.value[index] = data
    }
    if (currentRule.value?.id === id) {
      currentRule.value = data
    }
    return data
  }

  async function deleteRule(id: number) {
    await deleteRuleAPI(id)
    rules.value = rules.value.filter(r => r.id !== id)
    if (currentRule.value?.id === id) {
      currentRule.value = null
    }
  }

  async function activateRule(id: number) {
    await activateRuleAPI(id)
    const rule = rules.value.find(r => r.id === id)
    if (rule) {
      rule.status = 'ACTIVE'
    }
  }

  async function deactivateRule(id: number) {
    await deactivateRuleAPI(id)
    const rule = rules.value.find(r => r.id === id)
    if (rule) {
      rule.status = 'INACTIVE'
    }
  }

  async function fetchActiveRules() {
    const data = await getActiveRulesAPI()
    return data
  }

  async function fetchRulesByWorkstation(workstationId: string) {
    const data = await getRulesByWorkstationAPI(workstationId)
    return data
  }

  return {
    rules,
    currentRule,
    loading,
    total,
    fetchRules,
    fetchRuleById,
    createRule,
    updateRule,
    deleteRule,
    activateRule,
    deactivateRule,
    fetchActiveRules,
    fetchRulesByWorkstation,
  }
})