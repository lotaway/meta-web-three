package com.metawebthree.finance.application.command.cash;

import com.metawebthree.finance.application.command.cash.dto.*;
import com.metawebthree.finance.domain.entity.cash.*;
import com.metawebthree.finance.domain.repository.cash.*;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.math.BigDecimal;
import java.time.LocalDateTime;
import java.time.temporal.WeekFields;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.UUID;

@Service
public class CashCommandService {
    private final CashPlanRepository cashPlanRepository;
    private final BankAccountRepository bankAccountRepository;
    private final BankReconciliationRepository bankReconciliationRepository;
    private final CashTransferRepository cashTransferRepository;
    private final CashFlowForecastRepository cashFlowForecastRepository;

    public CashCommandService(CashPlanRepository cashPlanRepository,
                              BankAccountRepository bankAccountRepository,
                              BankReconciliationRepository bankReconciliationRepository,
                              CashTransferRepository cashTransferRepository,
                              CashFlowForecastRepository cashFlowForecastRepository) {
        this.cashPlanRepository = cashPlanRepository;
        this.bankAccountRepository = bankAccountRepository;
        this.bankReconciliationRepository = bankReconciliationRepository;
        this.cashTransferRepository = cashTransferRepository;
        this.cashFlowForecastRepository = cashFlowForecastRepository;
    }

    // Cash Plan operations
    private void validateCashPlanPeriod(CashPlan.CashPlanType type, String period, java.time.LocalDate startDate, java.time.LocalDate endDate) {
        if (period == null || period.isBlank()) {
            throw new IllegalArgumentException("Cash plan period is required");
        }
        java.time.LocalDate expectedStart;
        java.time.LocalDate expectedEnd;
        Matcher annual = Pattern.compile("FY(\\d{4})").matcher(period);
        Matcher quarterly = Pattern.compile("Q([1-4])_(\\d{4})").matcher(period);
        Matcher monthly = Pattern.compile("M(\\d{4})_(0[1-9]|1[0-2])").matcher(period);
        Matcher weekly = Pattern.compile("W(\\d{4})_(0[1-9]|[1-4][0-9]|5[0-3])").matcher(period);
        try {
            if (type == CashPlan.CashPlanType.ANNUAL && annual.matches()) {
                int year = Integer.parseInt(annual.group(1));
                expectedStart = java.time.LocalDate.of(year, 1, 1);
                expectedEnd = java.time.LocalDate.of(year, 12, 31);
            } else if (type == CashPlan.CashPlanType.QUARTERLY && quarterly.matches()) {
                int quarter = Integer.parseInt(quarterly.group(1));
                int year = Integer.parseInt(quarterly.group(2));
                int month = (quarter - 1) * 3 + 1;
                expectedStart = java.time.LocalDate.of(year, month, 1);
                expectedEnd = expectedStart.plusMonths(3).minusDays(1);
            } else if (type == CashPlan.CashPlanType.MONTHLY && monthly.matches()) {
                int year = Integer.parseInt(monthly.group(1));
                int month = Integer.parseInt(monthly.group(2));
                expectedStart = java.time.LocalDate.of(year, month, 1);
                expectedEnd = expectedStart.plusMonths(1).minusDays(1);
            } else if (type == CashPlan.CashPlanType.WEEKLY && weekly.matches()) {
                int year = Integer.parseInt(weekly.group(1));
                int week = Integer.parseInt(weekly.group(2));
                java.time.LocalDate januaryFourth = java.time.LocalDate.of(year, 1, 4);
                expectedStart = januaryFourth.with(WeekFields.ISO.weekOfWeekBasedYear(), week)
                        .with(WeekFields.ISO.dayOfWeek(), 1);
                if (expectedStart.get(WeekFields.ISO.weekBasedYear()) != year
                        || expectedStart.get(WeekFields.ISO.weekOfWeekBasedYear()) != week) {
                    throw new IllegalArgumentException("ISO week does not exist in the selected year");
                }
                expectedEnd = expectedStart.plusDays(6);
            } else {
                throw new IllegalArgumentException("Cash plan type and period are not supported together");
            }
        } catch (java.time.DateTimeException | NumberFormatException exception) {
            throw new IllegalArgumentException("Cash plan period is invalid", exception);
        }
        if (!expectedStart.equals(startDate) || !expectedEnd.equals(endDate)) {
            throw new IllegalArgumentException("Cash plan dates must match the selected period");
        }
    }

    @Transactional
    public Long createCashPlan(CashPlanCreateCommand command) {
        if (command.getPlanCode() == null || command.getPlanCode().isBlank()
                || command.getPlanName() == null || command.getPlanName().isBlank()
                || command.getType() == null || command.getPeriod() == null
                || command.getStartDate() == null || command.getEndDate() == null
                || command.getStartDate().isAfter(command.getEndDate())) {
            throw new IllegalArgumentException("Cash plan details and a valid date range are required");
        }
        CashPlan.CashPlanType planType = CashPlan.CashPlanType.valueOf(command.getType());
        validateCashPlanPeriod(planType, command.getPeriod(), command.getStartDate(), command.getEndDate());
        CashPlan cashPlan = new CashPlan();
        cashPlan.create(
            command.getPlanCode(),
            command.getPlanName(),
            planType,
            command.getPeriod(),
            command.getStartDate(),
            command.getEndDate(),
            command.getDepartmentId(),
            command.getDepartmentName(),
            command.getCreatedBy(),
            command.getCreatorName()
        );
        cashPlan.setRemark(command.getRemark());
        
        Long planId = cashPlanRepository.save(cashPlan);
        
        if (command.getLines() != null && !command.getLines().isEmpty()) {
            int sort = 0;
            for (CashPlanCreateCommand.CashPlanLineCreateCommand lineCmd : command.getLines()) {
                if (lineCmd == null || lineCmd.getCategoryCode() == null || lineCmd.getCategoryCode().isBlank()
                        || lineCmd.getCategoryName() == null || lineCmd.getCategoryName().isBlank()
                        || lineCmd.getFlowDirection() == null || lineCmd.getPlannedAmount() == null
                        || lineCmd.getPlannedAmount().signum() < 0 || lineCmd.getPlannedDate() == null
                        || lineCmd.getPlannedDate().isBefore(command.getStartDate())
                        || lineCmd.getPlannedDate().isAfter(command.getEndDate())) {
                    throw new IllegalArgumentException("Cash plan line details are invalid");
                }
                CashPlanLine line = new CashPlanLine();
                line.create(planId, lineCmd.getCategoryCode(), lineCmd.getCategoryName(),
                           CashPlanLine.CashFlowDirection.valueOf(lineCmd.getFlowDirection()),
                           lineCmd.getPlannedAmount(), lineCmd.getPlannedDate(), sort++);
                line.setRemark(lineCmd.getRemark());
                cashPlanRepository.saveLine(line);
                cashPlan.addLine(line);
            }
            cashPlanRepository.update(cashPlan);
        }

        return planId;
    }

    @Transactional
    public void updateCashPlan(Long id, CashPlanCreateCommand command) {
        CashPlan cashPlan = cashPlanRepository.findById(id)
            .orElseThrow(() -> new IllegalArgumentException("Cash plan not found"));
        if (cashPlan.getStatus() != CashPlan.CashPlanStatus.DRAFT) {
            throw new IllegalStateException("Only draft cash plan can be updated");
        }
        if (command.getPlanName() == null || command.getPlanName().isBlank()
                || command.getStartDate() == null || command.getEndDate() == null
                || command.getStartDate().isAfter(command.getEndDate())) {
            throw new IllegalArgumentException("Cash plan name and valid date range are required");
        }
        validateCashPlanPeriod(cashPlan.getType(), cashPlan.getPeriod(), command.getStartDate(), command.getEndDate());
        cashPlan.setPlanName(command.getPlanName());
        cashPlan.setStartDate(command.getStartDate());
        cashPlan.setEndDate(command.getEndDate());
        cashPlan.setRemark(command.getRemark());
        if (command.getLines() != null) {
            if (command.getLines().isEmpty()) {
                throw new IllegalArgumentException("Cash plan must contain at least one line");
            }
            java.util.List<CashPlanLine> lines = new java.util.ArrayList<>();
            int sort = 0;
            for (CashPlanCreateCommand.CashPlanLineCreateCommand lineCommand : command.getLines()) {
                if (lineCommand == null || lineCommand.getCategoryCode() == null || lineCommand.getCategoryCode().isBlank()
                        || lineCommand.getCategoryName() == null || lineCommand.getCategoryName().isBlank()
                        || lineCommand.getFlowDirection() == null || lineCommand.getPlannedAmount() == null
                        || lineCommand.getPlannedAmount().signum() < 0 || lineCommand.getPlannedDate() == null
                        || lineCommand.getPlannedDate().isBefore(command.getStartDate())
                        || lineCommand.getPlannedDate().isAfter(command.getEndDate())) {
                    throw new IllegalArgumentException("Cash plan line details are invalid");
                }
                CashPlanLine line = new CashPlanLine();
                line.create(id, lineCommand.getCategoryCode(), lineCommand.getCategoryName(),
                        CashPlanLine.CashFlowDirection.valueOf(lineCommand.getFlowDirection()),
                        lineCommand.getPlannedAmount(), lineCommand.getPlannedDate(), sort++);
                line.setRemark(lineCommand.getRemark());
                lines.add(line);
            }
            cashPlanRepository.replaceLines(id, lines);
            cashPlan.setLines(lines);
            java.math.BigDecimal inflow = lines.stream()
                    .filter(line -> line.getFlowDirection() == CashPlanLine.CashFlowDirection.INFLOW)
                    .map(CashPlanLine::getPlannedAmount)
                    .reduce(java.math.BigDecimal.ZERO, java.math.BigDecimal::add);
            java.math.BigDecimal outflow = lines.stream()
                    .filter(line -> line.getFlowDirection() == CashPlanLine.CashFlowDirection.OUTFLOW)
                    .map(CashPlanLine::getPlannedAmount)
                    .reduce(java.math.BigDecimal.ZERO, java.math.BigDecimal::add);
            cashPlan.setInflowAmount(inflow);
            cashPlan.setOutflowAmount(outflow);
            cashPlan.setTotalAmount(inflow.subtract(outflow));
        }
        cashPlan.setUpdatedAt(LocalDateTime.now());
        cashPlanRepository.update(cashPlan);
    }

    @Transactional
    public void submitCashPlan(Long id) {
        CashPlan cashPlan = cashPlanRepository.findById(id)
            .orElseThrow(() -> new IllegalArgumentException("Cash plan not found"));
        cashPlan.submitForApproval();
        cashPlanRepository.update(cashPlan);
    }

    @Transactional
    public void approveCashPlan(Long id, Long approverId, String approverName) {
        CashPlan cashPlan = cashPlanRepository.findById(id)
            .orElseThrow(() -> new IllegalArgumentException("Cash plan not found"));
        cashPlan.approve(approverId, approverName);
        cashPlanRepository.update(cashPlan);
    }

    @Transactional
    public void rejectCashPlan(Long id) {
        CashPlan cashPlan = cashPlanRepository.findById(id)
            .orElseThrow(() -> new IllegalArgumentException("Cash plan not found"));
        cashPlan.reject();
        cashPlanRepository.update(cashPlan);
    }

    @Transactional
    public void deleteCashPlan(Long id) {
        cashPlanRepository.deleteById(id);
    }

    // Bank Account operations
    @Transactional
    public Long createBankAccount(BankAccountCreateCommand command) {
        BankAccount account = new BankAccount();
        account.create(
            command.getAccountCode(),
            command.getAccountName(),
            command.getBankName(),
            command.getAccountNumber(),
            command.getAccountType(),
            command.getCurrency() != null ? command.getCurrency() : "CNY",
            command.getCreatedBy(),
            command.getCreatorName()
        );
        account.setRemark(command.getRemark());
        return bankAccountRepository.save(account);
    }

    @Transactional
    public void updateBankAccount(Long id, BankAccountUpdateCommand command) {
        BankAccount account = bankAccountRepository.findById(id)
            .orElseThrow(() -> new IllegalArgumentException("Bank account not found"));
        account.updateProfile(command.getAccountName(), command.getRemark());
        bankAccountRepository.update(account);
    }

    @Transactional
    public void freezeBankAccount(Long id) {
        BankAccount account = bankAccountRepository.findById(id)
            .orElseThrow(() -> new IllegalArgumentException("Bank account not found"));
        account.freeze();
        bankAccountRepository.update(account);
    }

    @Transactional
    public void unfreezeBankAccount(Long id) {
        BankAccount account = bankAccountRepository.findById(id)
            .orElseThrow(() -> new IllegalArgumentException("Bank account not found"));
        account.unfreeze();
        bankAccountRepository.update(account);
    }

    @Transactional
    public void closeBankAccount(Long id) {
        BankAccount account = bankAccountRepository.findById(id)
            .orElseThrow(() -> new IllegalArgumentException("Bank account not found"));
        account.close();
        bankAccountRepository.update(account);
    }

    @Transactional
    public void deleteBankAccount(Long id) {
        bankAccountRepository.deleteById(id);
    }

    // Cash Transfer operations
    @Transactional
    public Long createCashTransfer(CashTransferCreateCommand command) {
        if (command.getFromAccountId() == null || command.getToAccountId() == null) {
            throw new IllegalArgumentException("Source and destination accounts are required");
        }
        if (command.getAmount() == null || command.getAmount().signum() <= 0) {
            throw new IllegalArgumentException("Transfer amount must be greater than zero");
        }
        if (command.getType() == null || command.getType().isBlank()) {
            throw new IllegalArgumentException("Transfer type is required");
        }
        BankAccount fromAccount = bankAccountRepository.findById(command.getFromAccountId())
            .orElseThrow(() -> new IllegalArgumentException("Source bank account not found"));
        BankAccount toAccount = bankAccountRepository.findById(command.getToAccountId())
            .orElseThrow(() -> new IllegalArgumentException("Destination bank account not found"));
        if (fromAccount.getId().equals(toAccount.getId())) {
            throw new IllegalArgumentException("Source and destination accounts must differ");
        }
        if (fromAccount.getStatus() != BankAccount.BankAccountStatus.ACTIVE
                || !Boolean.TRUE.equals(fromAccount.getIsActive())
                || toAccount.getStatus() != BankAccount.BankAccountStatus.ACTIVE
                || !Boolean.TRUE.equals(toAccount.getIsActive())) {
            throw new IllegalStateException("Both bank accounts must be active");
        }
        String fromCurrency = fromAccount.getCurrency() != null ? fromAccount.getCurrency() : "CNY";
        String toCurrency = toAccount.getCurrency() != null ? toAccount.getCurrency() : "CNY";
        if (!fromCurrency.equalsIgnoreCase(toCurrency)) {
            throw new IllegalArgumentException("Source and destination account currencies must match");
        }
        CashTransfer transfer = new CashTransfer();
        transfer.create(
            command.getTransferNo() != null ? command.getTransferNo() : generateTransferNo(),
            fromAccount.getId(),
            fromAccount.getAccountName(),
            toAccount.getId(),
            toAccount.getAccountName(),
            command.getAmount(),
            fromCurrency,
            CashTransfer.CashTransferType.valueOf(command.getType()),
            command.getPurpose(),
            command.getCreatedBy(),
            command.getCreatorName()
        );
        transfer.setRemark(command.getRemark());
        return cashTransferRepository.save(transfer);
    }

    @Transactional
    public void updateCashTransfer(Long id, CashTransferUpdateCommand command) {
        CashTransfer transfer = cashTransferRepository.findById(id)
            .orElseThrow(() -> new IllegalArgumentException("Cash transfer not found"));
        if (transfer.getStatus() != CashTransfer.CashTransferStatus.DRAFT) {
            throw new IllegalStateException("Only draft cash transfers can be updated");
        }
        if (command.getFromAccountId() == null || command.getToAccountId() == null
                || command.getAmount() == null || command.getAmount().signum() <= 0
                || command.getType() == null || command.getPurpose() == null || command.getPurpose().isBlank()) {
            throw new IllegalArgumentException("Transfer accounts, amount, type and purpose are required");
        }
        BankAccount fromAccount = bankAccountRepository.findById(command.getFromAccountId())
            .orElseThrow(() -> new IllegalArgumentException("Source bank account not found"));
        BankAccount toAccount = bankAccountRepository.findById(command.getToAccountId())
            .orElseThrow(() -> new IllegalArgumentException("Destination bank account not found"));
        if (fromAccount.getId().equals(toAccount.getId())) {
            throw new IllegalArgumentException("Source and destination accounts must differ");
        }
        if (fromAccount.getStatus() != BankAccount.BankAccountStatus.ACTIVE
                || !Boolean.TRUE.equals(fromAccount.getIsActive())
                || toAccount.getStatus() != BankAccount.BankAccountStatus.ACTIVE
                || !Boolean.TRUE.equals(toAccount.getIsActive())) {
            throw new IllegalStateException("Both bank accounts must be active");
        }
        String fromCurrency = fromAccount.getCurrency() != null ? fromAccount.getCurrency() : "CNY";
        String toCurrency = toAccount.getCurrency() != null ? toAccount.getCurrency() : "CNY";
        if (!fromCurrency.equalsIgnoreCase(toCurrency)) {
            throw new IllegalArgumentException("Source and destination account currencies must match");
        }
        transfer.updateDraft(fromAccount.getId(), fromAccount.getAccountName(), toAccount.getId(),
                toAccount.getAccountName(), command.getAmount(), fromCurrency,
                CashTransfer.CashTransferType.valueOf(command.getType()), command.getPurpose(), command.getRemark());
        cashTransferRepository.update(transfer);
    }

    @Transactional
    public void submitCashTransfer(Long id) {
        CashTransfer transfer = cashTransferRepository.findById(id)
            .orElseThrow(() -> new IllegalArgumentException("Cash transfer not found"));
        transfer.submitForApproval();
        cashTransferRepository.update(transfer);
    }

    @Transactional
    public void approveCashTransfer(Long id, Long approverId, String approverName) {
        CashTransfer transfer = cashTransferRepository.findById(id)
            .orElseThrow(() -> new IllegalArgumentException("Cash transfer not found"));
        transfer.approve(approverId, approverName);
        
        // Execute the transfer
        BankAccount fromAccount = bankAccountRepository.findById(transfer.getFromAccountId())
            .orElseThrow(() -> new IllegalArgumentException("From account not found"));
        BankAccount toAccount = bankAccountRepository.findById(transfer.getToAccountId())
            .orElseThrow(() -> new IllegalArgumentException("To account not found"));
        if (fromAccount.getStatus() != BankAccount.BankAccountStatus.ACTIVE
                || !Boolean.TRUE.equals(fromAccount.getIsActive())
                || toAccount.getStatus() != BankAccount.BankAccountStatus.ACTIVE
                || !Boolean.TRUE.equals(toAccount.getIsActive())) {
            throw new IllegalStateException("Both bank accounts must be active");
        }
        String fromCurrency = fromAccount.getCurrency() != null ? fromAccount.getCurrency() : "CNY";
        String toCurrency = toAccount.getCurrency() != null ? toAccount.getCurrency() : "CNY";
        if (!fromCurrency.equalsIgnoreCase(toCurrency)) {
            throw new IllegalStateException("Source and destination account currencies must match");
        }

        fromAccount.withdraw(transfer.getAmount());
        toAccount.deposit(transfer.getAmount());
        
        bankAccountRepository.update(fromAccount);
        bankAccountRepository.update(toAccount);
        transfer.execute("System");
        
        cashTransferRepository.update(transfer);
    }

    @Transactional
    public void rejectCashTransfer(Long id) {
        CashTransfer transfer = cashTransferRepository.findById(id)
            .orElseThrow(() -> new IllegalArgumentException("Cash transfer not found"));
        transfer.reject();
        cashTransferRepository.update(transfer);
    }

    @Transactional
    public void cancelCashTransfer(Long id) {
        CashTransfer transfer = cashTransferRepository.findById(id)
            .orElseThrow(() -> new IllegalArgumentException("Cash transfer not found"));
        transfer.cancel();
        cashTransferRepository.update(transfer);
    }

    @Transactional
    public void deleteCashTransfer(Long id) {
        cashTransferRepository.deleteById(id);
    }

    // Bank Reconciliation operations
    private java.util.List<BankReconciliation.ReconciliationItem> buildReconciliationItems(
            java.util.List<BankReconciliationCreateCommand.ReconciliationItemCreateCommand> itemCommands,
            java.time.LocalDate statementDate,
            java.time.LocalDate statementEndDate) {
        java.util.List<BankReconciliation.ReconciliationItem> items = new java.util.ArrayList<>();
        if (itemCommands == null) return items;
        for (BankReconciliationCreateCommand.ReconciliationItemCreateCommand itemCommand : itemCommands) {
            if (itemCommand == null || itemCommand.getItemType() == null || itemCommand.getItemType().isBlank()
                    || itemCommand.getItemDate() == null || itemCommand.getBankAmount() == null
                    || itemCommand.getBookAmount() == null || itemCommand.getBankAmount().signum() < 0
                    || itemCommand.getBookAmount().signum() < 0
                    || itemCommand.getItemDate().isBefore(statementDate)
                    || itemCommand.getItemDate().isAfter(statementEndDate)) {
                throw new IllegalArgumentException("Reconciliation item details are invalid");
            }
            BankReconciliation.ReconciliationItem.ReconciliationItemStatus itemStatus = itemCommand.getReconciliationStatus() == null
                    ? (itemCommand.getBankAmount().compareTo(itemCommand.getBookAmount()) == 0
                        ? BankReconciliation.ReconciliationItem.ReconciliationItemStatus.MATCHED
                        : BankReconciliation.ReconciliationItem.ReconciliationItemStatus.PENDING)
                    : BankReconciliation.ReconciliationItem.ReconciliationItemStatus.valueOf(itemCommand.getReconciliationStatus());
            BankReconciliation.ReconciliationItem item = new BankReconciliation.ReconciliationItem();
            item.setItemType(itemCommand.getItemType());
            item.setItemNo(itemCommand.getItemNo());
            item.setItemDate(itemCommand.getItemDate());
            item.setBankAmount(itemCommand.getBankAmount());
            item.setBookAmount(itemCommand.getBookAmount());
            item.setAmount(itemCommand.getBankAmount().subtract(itemCommand.getBookAmount()).abs());
            item.setReconciliationStatus(itemStatus);
            item.setDescription(itemCommand.getDescription());
            item.setRemark(itemCommand.getRemark());
            items.add(item);
        }
        return items;
    }

    @Transactional
    public Long createBankReconciliation(BankReconciliationCreateCommand command) {
        if (command.getBankAccountId() == null) {
            throw new IllegalArgumentException("Bank account is required");
        }
        if (command.getStatementDate() == null || command.getStatementEndDate() == null
                || command.getStatementDate().isAfter(command.getStatementEndDate())) {
            throw new IllegalArgumentException("Statement date range is invalid");
        }
        if (command.getBankBalance() == null || command.getBookBalance() == null
                || command.getBankBalance().signum() < 0 || command.getBookBalance().signum() < 0) {
            throw new IllegalArgumentException("Bank and book balances must be non-negative");
        }
        BankAccount account = bankAccountRepository.findById(command.getBankAccountId())
            .orElseThrow(() -> new IllegalArgumentException("Bank account not found"));
        if (account.getStatus() != BankAccount.BankAccountStatus.ACTIVE
                || !Boolean.TRUE.equals(account.getIsActive())) {
            throw new IllegalStateException("Bank account must be active");
        }
        BankReconciliation reconciliation = new BankReconciliation();
        reconciliation.create(
            command.getReconciliationNo() != null ? command.getReconciliationNo() : generateReconciliationNo(),
            account.getId(),
            account.getAccountName(),
            account.getBankName(),
            command.getStatementDate(),
            command.getStatementEndDate(),
            command.getBankBalance(),
            command.getBookBalance(),
            command.getCreatedBy(),
            command.getCreatorName()
        );
        reconciliation.setRemark(command.getRemark());
        reconciliation.setItems(buildReconciliationItems(command.getItems(), command.getStatementDate(), command.getStatementEndDate()));
        return bankReconciliationRepository.save(reconciliation);
    }

    @Transactional
    public void updateBankReconciliation(Long id, BankReconciliationUpdateCommand command) {
        BankReconciliation reconciliation = bankReconciliationRepository.findById(id)
            .orElseThrow(() -> new IllegalArgumentException("Bank reconciliation not found"));
        if (reconciliation.getStatus() != BankReconciliation.ReconciliationStatus.DRAFT) {
            throw new IllegalStateException("Only draft reconciliations can be updated");
        }
        if (command.getBankAccountId() == null || command.getStatementDate() == null
                || command.getStatementEndDate() == null || command.getStatementDate().isAfter(command.getStatementEndDate())
                || command.getBankBalance() == null || command.getBookBalance() == null
                || command.getBankBalance().signum() < 0 || command.getBookBalance().signum() < 0) {
            throw new IllegalArgumentException("Reconciliation details are invalid");
        }
        BankAccount account = bankAccountRepository.findById(command.getBankAccountId())
            .orElseThrow(() -> new IllegalArgumentException("Bank account not found"));
        if (account.getStatus() != BankAccount.BankAccountStatus.ACTIVE
                || !Boolean.TRUE.equals(account.getIsActive())) {
            throw new IllegalStateException("Bank account must be active");
        }
        java.util.List<BankReconciliation.ReconciliationItem> items = buildReconciliationItems(
                command.getItems(), command.getStatementDate(), command.getStatementEndDate());
        reconciliation.updateDraft(account.getId(), account.getAccountName(), account.getBankName(),
                command.getStatementDate(), command.getStatementEndDate(), command.getBankBalance(),
                command.getBookBalance(), command.getRemark(), items);
        bankReconciliationRepository.replaceItems(id, items);
        bankReconciliationRepository.update(reconciliation);
    }

    @Transactional
    public void submitBankReconciliation(Long id) {
        BankReconciliation reconciliation = bankReconciliationRepository.findById(id)
            .orElseThrow(() -> new IllegalArgumentException("Bank reconciliation not found"));
        reconciliation.submitForApproval();
        bankReconciliationRepository.update(reconciliation);
    }

    @Transactional
    public void approveBankReconciliation(Long id, Long approverId, String approverName) {
        BankReconciliation reconciliation = bankReconciliationRepository.findById(id)
            .orElseThrow(() -> new IllegalArgumentException("Bank reconciliation not found"));
        reconciliation.approve(approverId, approverName);
        bankReconciliationRepository.update(reconciliation);
    }

    @Transactional
    public void deleteBankReconciliation(Long id) {
        bankReconciliationRepository.deleteById(id);
    }

    // Cash Flow Forecast operations
    @Transactional
    public Long createCashFlowForecast(CashFlowForecastCreateCommand command) {
        if (command.getForecastDate() == null || command.getStartDate() == null || command.getEndDate() == null
                || command.getStartDate().isAfter(command.getEndDate())) {
            throw new IllegalArgumentException("Forecast date range is invalid");
        }
        if (command.getOpeningBalance() != null && command.getOpeningBalance().signum() < 0) {
            throw new IllegalArgumentException("Opening balance cannot be negative");
        }
        if (command.getItems() != null) {
            for (CashFlowForecastCreateCommand.ForecastItemCreateCommand item : command.getItems()) {
                if (item == null || item.getCategoryCode() == null || item.getCategoryCode().isBlank()
                        || item.getCategoryName() == null || item.getCategoryName().isBlank()
                        || item.getFlowDirection() == null || item.getAmount() == null
                        || item.getAmount().signum() < 0 || item.getPredictedDate() == null
                        || item.getPredictedDate().isBefore(command.getStartDate())
                        || item.getPredictedDate().isAfter(command.getEndDate())
                        || (item.getConfidenceLevel() != null
                            && (item.getConfidenceLevel() < 0 || item.getConfidenceLevel() > 100))) {
                    throw new IllegalArgumentException("Cash flow forecast item details are invalid");
                }
            }
        }
        CashFlowForecast forecast = new CashFlowForecast();
        forecast.create(
            command.getForecastNo() != null ? command.getForecastNo() : generateForecastNo(),
            command.getForecastDate(),
            command.getStartDate(),
            command.getEndDate(),
            command.getCurrency() != null ? command.getCurrency() : "CNY",
            command.getOpeningBalance() != null ? command.getOpeningBalance() : BigDecimal.ZERO,
            command.getCreatedBy(),
            command.getCreatorName()
        );
        forecast.setRemark(command.getRemark());
        forecast.setVersionGroupId(UUID.randomUUID().toString());
        forecast.setVersionNumber(1);
        
        Long forecastId = cashFlowForecastRepository.save(forecast);
        
        if (command.getItems() != null && !command.getItems().isEmpty()) {
            for (CashFlowForecastCreateCommand.ForecastItemCreateCommand itemCmd : command.getItems()) {
                CashFlowForecast.ForecastItem item = new CashFlowForecast.ForecastItem();
                item.setForecastId(forecastId);
                item.setCategoryCode(itemCmd.getCategoryCode());
                item.setCategoryName(itemCmd.getCategoryName());
                if (itemCmd.getFlowDirection() == null || itemCmd.getAmount() == null || itemCmd.getAmount().signum() < 0
                        || itemCmd.getPredictedDate() == null) {
                    throw new IllegalArgumentException("Forecast item direction, amount and date are required");
                }
                item.setFlowDirection(CashFlowForecast.ForecastItem.FlowDirection.valueOf(itemCmd.getFlowDirection()));
                item.setAmount(itemCmd.getAmount());
                item.setPredictedDate(itemCmd.getPredictedDate());
                item.setDescription(itemCmd.getDescription());
                item.setConfidenceLevel(itemCmd.getConfidenceLevel());
                item.setRemark(itemCmd.getRemark());
                cashFlowForecastRepository.saveItem(item);
            }
        }
        
        return forecastId;
    }

    @Transactional
    public Long createCashFlowForecastVersion(Long sourceId, CashFlowForecastCreateCommand command) {
        CashFlowForecast source = cashFlowForecastRepository.findById(sourceId)
                .orElseThrow(() -> new IllegalArgumentException("Cash flow forecast not found"));
        CashFlowForecast latest = cashFlowForecastRepository.findLatestByVersionGroupId(source.getVersionGroupId())
                .orElseThrow(() -> new IllegalStateException("Cash flow forecast version history is missing"));
        if (!latest.getId().equals(sourceId)) {
            throw new IllegalStateException("A new version can only be created from the latest forecast version");
        }
        if (command.getForecastDate() == null || command.getStartDate() == null || command.getEndDate() == null
                || command.getStartDate().isAfter(command.getEndDate())) {
            throw new IllegalArgumentException("Forecast date range is invalid");
        }
        if (command.getOpeningBalance() != null && command.getOpeningBalance().signum() < 0) {
            throw new IllegalArgumentException("Opening balance cannot be negative");
        }
        if (command.getItems() != null) {
            for (CashFlowForecastCreateCommand.ForecastItemCreateCommand item : command.getItems()) {
                if (item == null || item.getCategoryCode() == null || item.getCategoryCode().isBlank()
                        || item.getCategoryName() == null || item.getCategoryName().isBlank()
                        || item.getFlowDirection() == null || item.getAmount() == null
                        || item.getAmount().signum() < 0 || item.getPredictedDate() == null
                        || item.getPredictedDate().isBefore(command.getStartDate())
                        || item.getPredictedDate().isAfter(command.getEndDate())
                        || (item.getConfidenceLevel() != null
                            && (item.getConfidenceLevel() < 0 || item.getConfidenceLevel() > 100))) {
                    throw new IllegalArgumentException("Cash flow forecast item details are invalid");
                }
            }
        }
        CashFlowForecast version = new CashFlowForecast();
        version.create(generateForecastNo(), command.getForecastDate(), command.getStartDate(), command.getEndDate(),
                command.getCurrency() != null ? command.getCurrency() : source.getCurrency(),
                command.getOpeningBalance() != null ? command.getOpeningBalance() : BigDecimal.ZERO,
                command.getCreatedBy(), command.getCreatorName());
        version.setRemark(command.getRemark());
        version.setVersionGroupId(source.getVersionGroupId());
        version.setVersionNumber(source.getVersionNumber() + 1);
        version.setPreviousVersionId(source.getId());
        Long versionId = cashFlowForecastRepository.save(version);
        if (command.getItems() != null) {
            for (CashFlowForecastCreateCommand.ForecastItemCreateCommand itemCommand : command.getItems()) {
                CashFlowForecast.ForecastItem item = new CashFlowForecast.ForecastItem();
                item.setForecastId(versionId);
                item.setCategoryCode(itemCommand.getCategoryCode());
                item.setCategoryName(itemCommand.getCategoryName());
                item.setFlowDirection(CashFlowForecast.ForecastItem.FlowDirection.valueOf(itemCommand.getFlowDirection()));
                item.setAmount(itemCommand.getAmount());
                item.setPredictedDate(itemCommand.getPredictedDate());
                item.setDescription(itemCommand.getDescription());
                item.setConfidenceLevel(itemCommand.getConfidenceLevel());
                item.setRemark(itemCommand.getRemark());
                cashFlowForecastRepository.saveItem(item);
            }
        }
        return versionId;
    }

    @Transactional
    public void deleteCashFlowForecast(Long id) {
        CashFlowForecast forecast = cashFlowForecastRepository.findById(id)
                .orElseThrow(() -> new IllegalArgumentException("Cash flow forecast not found"));
        CashFlowForecast latest = cashFlowForecastRepository.findLatestByVersionGroupId(forecast.getVersionGroupId())
                .orElseThrow(() -> new IllegalStateException("Cash flow forecast version history is missing"));
        if (!latest.getId().equals(id) || forecast.getVersionNumber() > 1) {
            throw new IllegalStateException("Forecast versions with revision history cannot be deleted");
        }
        cashFlowForecastRepository.deleteById(id);
    }

    private String generateTransferNo() {
        return "TRF-" + LocalDateTime.now().toString().replace("-", "").replace(":", "").substring(0, 14) + "-" + UUID.randomUUID().toString().substring(0, 4).toUpperCase();
    }

    private String generateReconciliationNo() {
        return "REC-" + LocalDateTime.now().toString().replace("-", "").replace(":", "").substring(0, 14) + "-" + UUID.randomUUID().toString().substring(0, 4).toUpperCase();
    }

    private String generateForecastNo() {
        return "FCF-" + LocalDateTime.now().toString().replace("-", "").replace(":", "").substring(0, 14) + "-" + UUID.randomUUID().toString().substring(0, 4).toUpperCase();
    }
}