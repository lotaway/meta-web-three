package com.metawebthree.finance.domain.repository.cash;

import com.metawebthree.finance.domain.entity.cash.BankReconciliation;
import java.util.List;
import java.util.Optional;

public interface BankReconciliationRepository {
    Long save(BankReconciliation reconciliation);
    List<BankReconciliation.ReconciliationItem> findItemsByReconciliationId(Long reconciliationId);
    void replaceItems(Long reconciliationId, List<BankReconciliation.ReconciliationItem> items);
    Optional<BankReconciliation> findById(Long id);
    Optional<BankReconciliation> findByReconciliationNo(String reconciliationNo);
    List<BankReconciliation> findAll();
    List<BankReconciliation> findByBankAccountId(Long bankAccountId);
    List<BankReconciliation> findByStatus(BankReconciliation.ReconciliationStatus status);
    void update(BankReconciliation reconciliation);
    void deleteById(Long id);
}